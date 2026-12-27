import json
import unittest
from pathlib import Path

from enterprise_kb.store import CHANNELS, MODES, DenseLSA, MemoryStore, RedisState, symbols, tokenize


def sample(identifier, title, text, **kw):
    return dict(id=identifier, title=title, text=text, **kw)


class TestStore(unittest.TestCase):
    def setup_store(self):
        return MemoryStore([
            sample('a', '账单费用', '月度账单 出账金额', symbols=['demo_invoice', 'finance.amount']),
            sample('b', '到账流水', '实际到账收款', symbols=['demo_payment']),
            sample('private', '隔离内部凭证', '仅分析员可见：月度账单', acl=['analyst'], symbols=['private_ledger']),
            sample('z', '隔离异租户账单', '此文档存在其他租户内', tenant='other', symbols=['demo_invoice']),
        ])

    def test_scope_filters_every_channel_before_ranking(self):
        index = self.setup_store()
        for mode in MODES:
            ids = {x['id'] for x in index.search('月度账单 demo_invoice private_ledger', mode=mode, role='viewer')}
            self.assertNotIn('private', ids, mode)
            self.assertNotIn('z', ids, mode)
            self.assertIn('a', ids, mode)
        self.assertEqual(index.search('private_ledger', mode='symbol', role='analyst')[0]['id'], 'private')
        self.assertEqual(index.search('demo_invoice', mode='symbol', tenant='other')[0]['id'], 'z')
        self.assertEqual(index.search('demo_invoice', role='not-a-role'), [])

    def test_symbol_is_exact_and_vector_snapshot_roundtrips(self):
        index = self.setup_store()
        self.assertEqual(index.search('demo_invoic', mode='symbol'), [])
        self.assertEqual(index.search('finance.amount', mode='symbol')[0]['id'], 'a')
        self.assertEqual(symbols('FINANCE.AMOUNT 中'), {'finance.amount', 'finance', 'amount'})
        docs = [tokenize('账单 月度费用'), tokenize('到账 实际付款')]
        model = DenseLSA.fit(docs)
        restored = DenseLSA.restore(json.loads(json.dumps(model.snapshot())))
        self.assertEqual(restored.encode(docs[0]), model.encode(docs[0]))
        self.assertIsNone(restored.encode(['oov_term']))

    def test_fusion_and_defensive_result_copy(self):
        index = self.setup_store()
        hits = index.search('月度账单 demo_invoice')
        self.assertTrue(set(hits[0]['channels']).issubset(CHANNELS))
        self.assertEqual(hits[0]['id'], 'a')
        hits[0]['acl'].clear()
        self.assertIn('viewer', index.search('demo_invoice', mode='symbol')[0]['acl'])
        with self.assertRaises(ValueError):
            index.search('demo_invoice', mode='invalid')

    def test_redis_key_scope_format(self):
        self.assertEqual(RedisState._key('trace', 'actor.run'), 'kb:v3:trace:actor.run')
        with self.assertRaises(ValueError):
            RedisState._key('trace:actor', 'run')


if __name__ == '__main__':
    unittest.main()
