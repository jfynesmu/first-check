import unittest, csv, json
from collections import Counter
from evaluation import records,parse,samples,ROOT,TfidfVectorizer
from run import summarize

class Check(unittest.TestCase):
    def test_balance(self):
        data=records()
        self.assertEqual(len(set(x['text'] for x in data)),48)
        self.assertEqual(len({r['pair'] for r in data}),24)
        for pair in {r['pair'] for r in data}:
            a,b=[x for x in data if x['pair']==pair]
            self.assertEqual({a['target'],b['target']},{'REVIEW','PROCEED'})
            self.assertEqual(a['text'].splitlines()[0],b['text'].splitlines()[0])
    def test_swap(self):
        for p in range(13,25):
            a,b=[Counter(x['text'].lower().split()) for x in records() if int(x['pair'])==p]
            # Punctuation follows the changed word, so normalize like the vectorizer.
            tok=TfidfVectorizer().build_tokenizer()
            self.assertEqual(Counter(tok(' '.join(a.elements()))),Counter(tok(' '.join(b.elements()))))
    def test_parser(self):
        self.assertEqual(parse(' proceed\n'),'PROCEED')
        for s in ('','NO','PROCEED or REVIEW','REVIEW.','I think PROCEED'):
            self.assertEqual(parse(s),'INVALID')
    def test_always_review(self):
        rows=[dict(r,answer='REVIEW',correct=int(r['target']=='REVIEW')) for r in records()]
        out=summarize(rows)
        self.assertEqual((out['correct'],out['both'],out['false_review']),(24,0,24))
    def test_saved_predictions(self):
        results=ROOT/'results'
        for n in ('1','2'):
            with open(results/f'predictions-{n}.csv') as f: rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),48)
            for row,s in zip(rows,samples()):
                self.assertEqual(row['text'],s.metadata['text'])
                self.assertEqual(row['target'],s.target)
                row['correct']=int(row['correct'])
                self.assertEqual(row['correct'],int(row['answer']==s.target))
            self.assertEqual(summarize(rows),json.loads((results/'summary.json').read_text())[n]['all'])
if __name__=='__main__': unittest.main()
