"""Exercise real SDK retries and callbacks against a local HTTP mock."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
import threading

import httpx
from langchain_openai import ChatOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from language_models.call_audit import attach_call_audit, record_structured_failure
from language_models.call_journal import JournalHTTPClient, ACTIVE_CALL
from network.workflow.component_setup import build_hooks


class JournalTests(unittest.TestCase):
    def test_shared_client_keeps_parallel_cases_separate(self):
        barrier = threading.Barrier(2)
        with tempfile.TemporaryDirectory() as temp:
            def handler(request):
                barrier.wait(timeout=10)
                text = json.loads(request.content)['messages'][0]['content']
                return httpx.Response(200, json={
                    'id':'chat-parallel', 'object':'chat.completion', 'created':0, 'model':'test',
                    'choices':[{'index':0,'finish_reason':'stop','message':{'role':'assistant','content':text}}]})
            client = JournalHTTPClient(transport=httpx.MockTransport(handler))
            base = ChatOpenAI(model='test',api_key='dummy-key',max_retries=0,http_client=client)
            def invoke(label):
                directory = Path(temp) / label
                model,_,_ = attach_call_audit(base,build_hooks(),directory)
                model.invoke(label)
                data = json.loads((directory/'calls.json').read_text())
                self.assertEqual(len(data['calls']),1)
                self.assertEqual(len(data['http_attempts']),1)
                http_id = data['http_attempts'][0]['id']
                request = json.loads((directory/(http_id+'.http-input.json')).read_text())
                self.assertEqual(request['body']['messages'][0]['content'],label)
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(invoke,['case-a','case-b']))
            client.close()

    def test_retry_durability_redaction_and_validation_failure(self):
        requests = []
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / 'calls'
            def handler(request):
                requests.append(request)
                # Request must already be durable before any provider response.
                live = json.loads((directory / 'calls.json').read_text())
                self.assertEqual(live['calls'][0]['status'], 'running')
                self.assertTrue(list(directory.glob('*.input.json')))
                if len(requests) == 1:
                    return httpx.Response(500, json={'error': {'message': 'temporary outage'}})
                return httpx.Response(200, json={
                    'id':'chat-test', 'object':'chat.completion', 'created':0, 'model':'test',
                    'choices':[{'index':0,'finish_reason':'stop','message':{'role':'assistant','content':'sk-test-secret done'}}],
                    'usage':{'prompt_tokens':20,'completion_tokens':5,'total_tokens':25}})
            client = JournalHTTPClient(transport=httpx.MockTransport(handler))
            model = ChatOpenAI(model='test', api_key='sk-test-secret', max_retries=1, http_client=client)
            model, audit, _ = attach_call_audit(model, build_hooks(), directory)
            result = model.invoke('test sk-test-secret')
            self.assertIn('done', result.content)
            record_structured_failure(model, 'Supervisor', 1, ValueError('bad schema sk-test-secret'))
            saved = json.loads((directory / 'calls.json').read_text())
            self.assertEqual(len(saved['http_attempts']), 2)
            self.assertEqual([r['http_status'] for r in saved['http_attempts']], [500,200])
            self.assertEqual([r['sdk_retry_count'] for r in saved['http_attempts']], ['0','1'])
            call = saved['calls'][0]
            self.assertEqual(call['tokens']['total_tokens'],25)
            self.assertEqual(call['node_failure']['node_attempt'],1)
            self.assertTrue(list(directory.glob('*.output.json')))
            for p in directory.iterdir():
                self.assertNotIn('sk-test-secret',p.read_text())
            self.assertIsNone(ACTIVE_CALL.get())
            client.close()

    def test_timeout_is_saved_without_case_completion(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            def handler(request):
                raise httpx.ReadTimeout('simulated read timeout',request=request)
            client = JournalHTTPClient(transport=httpx.MockTransport(handler))
            model = ChatOpenAI(model='test',api_key='test',max_retries=0,http_client=client)
            model,_,_=attach_call_audit(model,build_hooks(),directory)
            with self.assertRaises(Exception):model.invoke('timeout test')
            saved=json.loads((directory/'calls.json').read_text())
            self.assertEqual(saved['calls'][0]['status'],'error')
            self.assertEqual(saved['http_attempts'][0]['error']['error_type'],'ReadTimeout')
            self.assertTrue(list(directory.glob('*.error.json')))
            self.assertIn('ReadTimeout',(directory/'events.jsonl').read_text())
            client.close()


if __name__ == '__main__':unittest.main()
