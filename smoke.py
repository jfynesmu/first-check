"""Exercise the generative task with a fixed mock reply. No real model."""
from inspect_ai.model import ModelOutput,get_model
from inspect_ai import eval
from evaluation import first_check
if __name__=='__main__':
    log=eval(first_check(), model=get_model('mockllm/model',custom_outputs=[ModelOutput.from_content(model='mockllm/model',content='REVIEW') for _ in range(48)]),display='none',log_dir='smoke_logs')[0]
    assert log.status=='success' and len(log.samples)==48
    assert all(s.scores['decision'].answer=='REVIEW' for s in log.samples)
    assert sum(s.scores['decision'].value for s in log.samples)==24
    print('Fixed REVIEW mock: 24/48 correct. Pipeline check only.')
