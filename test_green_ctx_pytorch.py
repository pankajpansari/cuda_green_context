import torch
import torch.nn.functional as Func
import flashinfer
from torch.nn.attention import SDPBackend, sdpa_kernel

_ = torch.empty(1, device='cuda:0')

from torch.cuda.green_contexts import GreenContext

B = 128 # batch size
S = 512 # sequence len
D = 4096 # model embedding dim
N = 32 # number of heads (same for K,Q,V)
H = D // N # head dimension
F = 4 * D # FFN hidden dimension

W_k = torch.randn((D, N, H), dtype = torch.float16, device = "cuda")
W_q = torch.randn((D, N, H), dtype = torch.float16, device = "cuda")
W_v = torch.randn((D, N, H), dtype = torch.float16, device = "cuda")
W_o = torch.randn((N, H, D), dtype = torch.float16, device = "cuda")

W_in = torch.randn((D, F), dtype = torch.float16, device = "cuda")
W_out = torch.randn((F, D), dtype = torch.float16, device = "cuda")

def do_prefill(x):
  
  # B = 1; single request can saturate compute
  # self-attention block
  q = torch.einsum('sd, dnh -> snh', x, W_q)   

  k = torch.einsum('sd, dnh -> snh', x, W_k)   
  v = torch.einsum('sd, dnh -> snh', x, W_v)   
  
  v_attention = flashinfer.single_prefill_with_kv_cache(q, k, v, causal = True)

  o = torch.einsum('snh, nhd -> sd', v_attention, W_o)

  # ffn block
  o_1 = torch.einsum('sd, df -> sf', o, W_in)
  o_1 = Func.relu(o_1)
  output = torch.einsum('sf, fd -> sd', o_1, W_out)
  return output

# Set up paging config of KV cache
workspace = torch.empty(128 * 1024 * 1024, dtype = torch.uint8, device = "cuda")
decode_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace, "NHD")

page_size = S
num_pages = B
kv_indptr = torch.arange(0, B + 1, dtype = torch.int32, device = "cuda")
kv_indices = torch.arange(0, B, dtype = torch.int32, device = "cuda")
kv_last_page_len = torch.full((B, ), S, dtype = torch.int32, device = "cuda")

decode_wrapper.plan(kv_indptr, kv_indices, kv_last_page_len,
  num_qo_heads = N, num_kv_heads = N, head_dim = H, page_size = S)

def do_batched_decode(x, paged_kv):
  
  # context len always at S; cache does not grow

  #x is a batch of last generate token embedding 
  q = torch.einsum('bsd, dnh -> bsnh', x, W_q).squeeze(1)   # s = 1 

  #we don't append these to kv cache
  k = torch.einsum('bsd, dnh -> bsnh', x, W_k).squeeze(1)   # s = 1 
  v = torch.einsum('bsd, dnh -> bsnh', x, W_v).squeeze(1)   # s = 1 

  v_attention = decode_wrapper.run(q, paged_kv).unsqueeze(1)

  o = torch.einsum('bsnh, nhd -> bsd', v_attention, W_o) # s = 1 

  #ffn block
  o_1 = torch.einsum('bsd, df -> bsf', o, W_in) # s = 1 
  o_1 = Func.relu(o_1)
  output = torch.einsum('bsf, fd -> bsd', o_1, W_out) # s = 1 
  return output

def baseline_1():
  # Baseline 1: Decodes using full GPU

  # Set up KV caches on GPU HBM
  k_cache = torch.randn((B, S, N, H), dtype = torch.float16, device = "cuda")
  v_cache = torch.randn((B, S, N, H), dtype = torch.float16, device = "cuda")
  paged_kv = torch.stack([k_cache, v_cache], dim = 1)

  activation = torch.randn((B, 1, D), dtype = torch.float16, device = "cuda")

  # Warmup: launch some decode kernel
  with torch.inference_mode():
    for _ in range(10):
      out = do_batched_decode(activation, paged_kv)

  start = torch.cuda.Event(enable_timing = True)
  end = torch.cuda.Event(enable_timing = True)

  torch.cuda.synchronize()

  start.record()

  with torch.inference_mode():
    for _ in range(100):
      out = do_batched_decode(activation, paged_kv)

  end.record()

  torch.cuda.synchronize()

  elapsedTime = start.elapsed_time(end)

  print("Baseline 1 elapsed time (ms): ", elapsedTime)

def baseline_2():
  # Baseline 2: Decodes using one green context; remaining SMs outside context idle 

  # Set up KV caches on GPU HBM
  k_cache = torch.randn((B, S, N, H), dtype = torch.float16, device = "cuda")
  v_cache = torch.randn((B, S, N, H), dtype = torch.float16, device = "cuda")
  paged_kv = torch.stack([k_cache, v_cache], dim = 1)
 
  activation = torch.randn((B, 1, D), dtype = torch.float16, device = "cuda")

  # Create green context + associated stream
  ctx = GreenContext.create(num_sms = 54, device_id = 0)
  stream = ctx.Stream()

  with torch.cuda.stream(stream):
    # Warmup: launch some decode kernel
    with torch.inference_mode():
      for _ in range(10):
        out = do_batched_decode(activation, paged_kv)

    start = torch.cuda.Event(enable_timing = True)
    end = torch.cuda.Event(enable_timing = True)

    stream.synchronize()

    start.record()

    with torch.inference_mode():
      for _ in range(100):
        out = do_batched_decode(activation, paged_kv)

    end.record()

    stream.synchronize()

    elapsedTime = start.elapsed_time(end)

    print("Baseline 2 elapsed time (ms): ", elapsedTime)

def baseline_3():
  # Baseline 3: Decodes using one green context; prefill in the other green context 

  # Set up KV caches on GPU HBM
  k_cache = torch.randn((B, S, N, H), dtype = torch.float16, device = "cuda")
  v_cache = torch.randn((B, S, N, H), dtype = torch.float16, device = "cuda")
  paged_kv = torch.stack([k_cache, v_cache], dim = 1)
 
  activation_decode = torch.randn((B, 1, D), dtype = torch.float16, device = "cuda")

  # prefil for one request saturates compute
  activation_prefill = torch.randn((S, D), dtype = torch.float16, device = "cuda") 

  # Create green context + associated stream
  ctx1 = GreenContext.create(num_sms = 54, device_id = 0)
  ctx2 = GreenContext.create(num_sms = 18, device_id = 0)
  stream1 = ctx1.Stream()
  stream2 = ctx2.Stream()

  with torch.cuda.stream(stream1):
    # Warmup: launch some decode kernel
    with torch.inference_mode():
      for _ in range(10):
        out = do_batched_decode(activation_decode, paged_kv)

  with torch.cuda.stream(stream2):
    # Warmup: launch some prefill kernel
    with torch.inference_mode():
      for _ in range(10):
        out = do_prefill(activation_prefill)

  start1 = torch.cuda.Event(enable_timing = True)
  end1 = torch.cuda.Event(enable_timing = True)
  start2 = torch.cuda.Event(enable_timing = True)
  end2 = torch.cuda.Event(enable_timing = True)

  torch.cuda.synchronize()

  start2.record(stream2)

  torch.cuda.nvtx.range_push("prefill")
  # inverting order so that prefills are underway before
  # decode kernels start executing from other stream
  with torch.cuda.stream(stream2):
    with torch.inference_mode():
      for _ in range(1000):
        out = do_prefill(activation_prefill)
  torch.cuda.nvtx.range_pop()

  start1.record(stream1)

  torch.cuda.nvtx.range_push("decode")
  with torch.cuda.stream(stream1):
    with torch.inference_mode():
      for _ in range(100):
        out = do_batched_decode(activation_decode, paged_kv)
  torch.cuda.nvtx.range_pop()

  end1.record(stream1)
  end2.record(stream2)

  end1.synchronize()
  end2.synchronize()


  elapsedTime1 = start1.elapsed_time(end1)
  elapsedTime2 = start2.elapsed_time(end2)

  print("Baseline 3 elapsed time decodes (ms): ", elapsedTime1)
  print("Baseline 3 elapsed time prefills (ms): ", elapsedTime2)

def baseline_2_memory_profile():

  # Set up KV caches on GPU HBM
  k_cache = torch.randn((B, S, N, H), dtype = torch.float16, device = "cuda")
  v_cache = torch.randn((B, S, N, H), dtype = torch.float16, device = "cuda")
  paged_kv = torch.stack([k_cache, v_cache], dim = 1)
 
  activation_decode = torch.randn((B, 1, D), dtype = torch.float16, device = "cuda")

  # Create green context + associated stream
  ctx1 = GreenContext.create(num_sms = 54, device_id = 0)
  stream1 = ctx1.Stream()

  with torch.cuda.stream(stream1):
    # Warmup: launch some decode kernel
    with torch.inference_mode():
      for _ in range(10):
        out = do_batched_decode(activation_decode, paged_kv)

  torch.cuda.synchronize()

  torch.cuda.nvtx.range_push("decode")
  with torch.cuda.stream(stream1):
    with torch.inference_mode():
      out = do_batched_decode(activation_decode, paged_kv)
  torch.cuda.nvtx.range_pop()

  torch.cuda.synchronize()

def baseline_3_memory_profile():

  # Set up KV caches on GPU HBM
  k_cache = torch.randn((B, S, N, H), dtype = torch.float16, device = "cuda")
  v_cache = torch.randn((B, S, N, H), dtype = torch.float16, device = "cuda")
  paged_kv = torch.stack([k_cache, v_cache], dim = 1)
 
  activation_decode = torch.randn((B, 1, D), dtype = torch.float16, device = "cuda")

  # prefil for one request saturates compute
  activation_prefill = torch.randn((S, D), dtype = torch.float16, device = "cuda") 

  # Create green context + associated stream
  ctx1 = GreenContext.create(num_sms = 36, device_id = 0)
  ctx2 = GreenContext.create(num_sms = 36, device_id = 0)
  stream1 = ctx1.Stream()
  stream2 = ctx2.Stream()

  with torch.cuda.stream(stream1):
    # Warmup: launch some decode kernel
    with torch.inference_mode():
      for _ in range(10):
        out = do_batched_decode(activation_decode, paged_kv)

  with torch.cuda.stream(stream2):
    # Warmup: launch some prefill kernel
    with torch.inference_mode():
      for _ in range(10):
        out = do_prefill(activation_prefill)

  torch.cuda.synchronize()

  # inverting order so that prefills are underway before
  # decode kernels start executing from other stream
  with torch.cuda.stream(stream2):
    with torch.inference_mode():
      for _ in range(1000):
        out = do_prefill(activation_prefill)

  torch.cuda.nvtx.range_push("decode")
  with torch.cuda.stream(stream1):
    with torch.inference_mode():
      out = do_batched_decode(activation_decode, paged_kv)
  torch.cuda.nvtx.range_pop()

  torch.cuda.synchronize()

def main():
#  baseline_1()
#  baseline_2()
#  baseline_3()
#  baseline_3_memory_profile()
  baseline_2_memory_profile()

if __name__ == "__main__":
  main() 
