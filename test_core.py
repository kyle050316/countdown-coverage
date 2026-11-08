"""CPU tests: exhaustive finite-outcome proof check and loss/mask gradients."""
import itertools
import math
import unittest
from collections import Counter
from core import canonical, group_statistics, metrics, solutions, verify


class CoreTests(unittest.TestCase):
    def test_verifier_and_classes(self):
        a = verify('1+(2+3)', [1, 2, 3], 6)
        b = verify('(3+1)+2', [1, 2, 3], 6)
        self.assertTrue(a[0]); self.assertEqual(a[1], b[1])
        self.assertNotEqual(verify('1*2*3', [1,2,3],6)[1], a[1])
        self.assertEqual(verify('8/(3-8/3)', [3,3,8,8],24)[0], True)
        self.assertTrue(verify('(1-3)*2', [1,2,3],-4)[0])
        for s in ['1+2+2', '6', '1+2+3=6', '<answer>1+2+3</answer>',
                  '1+2+3.0', '1+2+True', '__import__("os")', '1**2+3',
                  '3//2+1', '-1+2+3']:
            self.assertFalse(verify(s, [1,2,3],6)[0], s)
        self.assertFalse(verify('1/(2-2)', [1,2,2],0)[0])
        self.assertFalse(verify('1+1+2', [1,2,2],4)[0])

    def test_group_examples(self):
        a, s = group_statistics(['a']*6+['b']*2)
        for v in a[:6]: self.assertAlmostEqual(v, -4/21)
        for v in a[6:]: self.assertAlmostEqual(v, 4/7)
        self.assertEqual(group_statistics([None]*8)[0], [0.]*8)
        self.assertEqual(group_statistics(['a']*8)[0], [0.]*8)
        for v in group_statistics(['a']*4+['b']*4)[0]: self.assertAlmostEqual(v, 0.)
        self.assertNotEqual(group_statistics(['a']*5+['b']*3)[0], [0.]*8)

    def test_unbiased_gradient_exhaustive(self):
        # 3 correct classes and one error outcome; logits are the parameters.
        p = [.43, .19, .08, .30]
        target = [sum(p[i]*(1-p[i])*((i == k)-p[k]) for i in range(3)) for k in range(4)]
        errors = []
        for B in (3,4,5,6):
            ea, eh, enaive = [[0.]*4 for _ in range(3)]
            for ys in itertools.product(range(4), repeat=B):
                prob = math.prod(p[i] for i in ys)
                sig = [i if i < 3 else None for i in ys]
                A, _ = group_statistics(sig)
                naive, _ = group_statistics(sig, 'naive')
                counts = Counter(sig)
                h = [1-(counts[i]-1)/(B-1) if i is not None else 0. for i in sig]
                for j,y in enumerate(ys):
                    for k in range(4):
                        score = (y == k)-p[k]
                        ea[k] += prob*A[j]*score/B
                        eh[k] += prob*h[j]*score/B
                        enaive[k] += prob*naive[j]*score/B
            for actual in (ea,eh):
                errors.append(max(abs(x-y) for x,y in zip(actual,target)))
                self.assertLess(errors[-1],1e-12)
            self.assertGreater(max(abs(x-y) for x,y in zip(enaive,target)),1e-4)
        print('Max exhaustive gradient error:', max(errors))

    def test_metrics_subset_identity(self):
        sig = ['a','a','b',None,None]
        result = metrics(sig)
        for N in (1,2,4):
            subsets = list(itertools.combinations(sig,N))
            distinct = sum(len(set(x)-{None}) for x in subsets)/len(subsets)
            success = sum(any(s is not None for s in x) for x in subsets)/len(subsets)
            self.assertAlmostEqual(result[f'D{N}'],distinct)
            self.assertAlmostEqual(result[f'pass{N}'],success)
        self.assertAlmostEqual(result['kappa'],1/3)

    def test_enumerator(self):
        for nums,target in [([1,2,3],6),([3,3,8,8],24),([1,1,1,1],0)]:
            witness = solutions(nums,target)
            self.assertTrue(verify(witness,nums,target)[0])
            all_found = solutions(nums,target,True)
            self.assertGreater(len(all_found),0)
            for sig,expr in all_found.items():
                self.assertEqual(verify(expr,nums,target),(True,sig,'correct'))
        self.assertIsNone(solutions([1,1,1],100))

    def test_enumerator_against_brute_force(self):
        # Independent enumeration: 24 permutations x 4^3 ops x 5 tree shapes.
        signatures = set()
        for a,b,c,d in itertools.permutations(['1','2','3','4']):
            for x,y,z in itertools.product('+-*/',repeat=3):
                exprs = [f'(({a}{x}{b}){y}{c}){z}{d}',f'({a}{x}({b}{y}{c})){z}{d}',
                    f'({a}{x}{b}){y}({c}{z}{d})',f'{a}{x}(({b}{y}{c}){z}{d})',
                    f'{a}{x}({b}{y}({c}{z}{d}))']
                for expr in exprs:
                    ok,sig,_ = verify(expr,[1,2,3,4],24)
                    if ok: signatures.add(sig)
        self.assertEqual(signatures,set(solutions([1,2,3,4],24,True)))

    def test_loss_gradients_and_microbatches(self):
        import torch
        from train import policy_loss
        # Different response lengths, including a terminal token and padding.
        old = torch.tensor([[-.2,-.3,-.4],[-.5,-.6,0.],[-.7,0.,0.]],dtype=torch.float64)
        mask = torch.tensor([[1,1,1],[1,1,0],[1,0,0]],dtype=torch.bool)
        advantage = torch.tensor([.3,-.7,.4],dtype=torch.float64)
        new = old.clone().requires_grad_()
        policy_loss(new,old,advantage,mask,3,64).backward()
        expected = -advantage[:,None]*mask/192
        torch.testing.assert_close(new.grad,expected)
        micro = old.clone().requires_grad_()
        for sl in [slice(0,2),slice(2,3)]:
            policy_loss(micro[sl],old[sl],advantage[sl],mask[sl],3,64).backward()
        torch.testing.assert_close(micro.grad,new.grad)
        eos = torch.tensor([[False,True,False],[False,False,False]])
        actual_mask = (eos.cumsum(-1)-eos.long()).eq(0)
        self.assertEqual(actual_mask.tolist(),[[True,True,False],[True,True,True]])

    def test_tiny_qwen_backward(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from train import token_logps, policy_loss
        torch.manual_seed(0)
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32,hidden_size=32,
            intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,
            num_key_value_heads=2,attention_dropout=0.))
        model.eval()
        ids = torch.randint(0,32,(3,7)); att = torch.ones_like(ids)
        old = token_logps(model,ids,att,3).detach()
        lp = token_logps(model,ids,att,3)
        torch.testing.assert_close(lp,old)
        loss = policy_loss(lp,old,torch.tensor([.5,-.3,-.2]),torch.ones_like(lp),3)
        loss.backward()
        norm = sum(p.grad.square().sum().item() for p in model.parameters() if p.grad is not None)
        self.assertTrue(math.isfinite(norm) and norm > 0)

    def test_lora_generation_and_reload(self):
        import copy
        import tempfile
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM, GenerationConfig
        from train import token_logps, policy_loss
        torch.manual_seed(10)
        base = Qwen2ForCausalLM(Qwen2Config(vocab_size=32,hidden_size=32,
            intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,
            num_key_value_heads=2,attention_dropout=0.))
        original = copy.deepcopy(base)
        model = get_peft_model(base,LoraConfig(r=4,lora_alpha=8,lora_dropout=0.,
            target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
        model.eval()
        gen = GenerationConfig(do_sample=True,temperature=1.,top_k=0,top_p=1.,
            repetition_penalty=1.,max_new_tokens=4,eos_token_id=[1,2],pad_token_id=0,
            return_dict_in_generate=True,output_scores=True)
        prefix = torch.tensor([[5,6,7]])
        with torch.no_grad():
            result = model.generate(input_ids=prefix,attention_mask=torch.ones_like(prefix),
                generation_config=gen,num_return_sequences=3)
        ids = result.sequences; completion = ids[:,3:]
        eos = completion.eq(1)|completion.eq(2)
        mask = (eos.cumsum(-1)-eos.long()).eq(0)
        att = torch.cat([torch.ones_like(ids[:,:3]),mask.long()],dim=1)
        old = token_logps(model,ids,att,3).detach()
        sampled = torch.stack(result.scores,dim=1).log_softmax(-1).gather(-1,completion[...,None]).squeeze(-1)
        torch.testing.assert_close(old[mask],sampled[mask],atol=1e-5,rtol=1e-5)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.enable_input_require_grads(); model.train()
        lp = token_logps(model,ids,att,3)
        torch.testing.assert_close(lp[mask],old[mask],atol=1e-5,rtol=1e-5)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-3)
        policy_loss(lp,old,torch.tensor([.5,-.3,-.2]),mask,3).backward()
        norm = sum(p.grad.square().sum().item() for p in model.parameters() if p.grad is not None)
        self.assertGreater(norm,0)
        optimizer.step(); model.eval()
        expected = token_logps(model,ids,att,3).detach()
        with tempfile.TemporaryDirectory() as path:
            model.save_pretrained(path)
            loaded = PeftModel.from_pretrained(original,path,is_trainable=True).eval()
            actual = token_logps(loaded,ids,att,3).detach()
        torch.testing.assert_close(actual,expected)


if __name__ == '__main__': unittest.main(verbosity=2)
