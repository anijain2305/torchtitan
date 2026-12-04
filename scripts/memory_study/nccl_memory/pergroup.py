import json, os, torch, torch.distributed as dist
G=1024**3
def nt():
    torch.cuda.synchronize(); f,t=torch.cuda.mem_get_info(); return (t-f-torch.cuda.memory_reserved())/G
dev=torch.device("cuda",int(os.environ["LOCAL_RANK"])); torch.cuda.set_device(dev)
dist.init_process_group("nccl",device_id=dev); w=dist.get_world_size()
x=torch.randn(32*2**20,device=dev,dtype=torch.bfloat16); y=torch.empty_like(x)
res={}
for cap in (None,8,4):
    o=dist.ProcessGroupNCCL.Options()
    if cap: o.config.max_ctas=cap
    b=nt(); g=dist.new_group(list(range(w)),pg_options=o)
    dist.all_reduce(x,group=g); dist.all_to_all_single(y,x,group=g)
    m=nt()-b
    torch.cuda.synchronize(); s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
    for _ in range(3): dist.all_to_all_single(y,x,group=g)
    s.record()
    for _ in range(10): dist.all_to_all_single(y,x,group=g)
    e.record(); torch.cuda.synchronize(); t=s.elapsed_time(e)/10/1e3
    res[f"max_ctas={cap}"]={"GiB":round(m,3),"a2a 64MiB GB/s":round(64*2**20*(w-1)/w/t/1e9,1)}
if dist.get_rank()==0: print(json.dumps(res))
dist.destroy_process_group()
