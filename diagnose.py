"""Post-hoc check for pairs that collapse to one feature vector."""
from evaluation import records, TfidfVectorizer
import numpy as np
import csv
import sys
data=records()
out=csv.writer(sys.stdout)
out.writerow(['max_ngram','pair','kind','max_absolute_difference','indistinguishable_at_1e-12'])
for n in (1,2):
    for pair in sorted({r['pair'] for r in data}):
        v=TfidfVectorizer(ngram_range=(1,n))
        v.fit([r['text'] for r in data if r['pair']!=pair])
        a,b=v.transform([r['text'] for r in data if r['pair']==pair]).toarray()
        diff=np.max(np.abs(a-b))
        out.writerow([n,pair,'cue' if int(pair)<=12 else 'swap',diff,int(diff<1e-12)])
