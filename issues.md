 1. /C:/Users/subha/Projects/helios/engine/engine.py:60 and /C:/Users/subha/Projects/helios/engine/engine.py:99: multi-request decoding is state-corrupt.        
     prefill() calls self.llm.reset() for every admitted request, and decode_step() then feeds each request’s last token into the same shared Llama context. With 
     two active requests, request A’s KV state is overwritten by request B’s prefill, then decode steps contaminate each other. The scheduler advertises          
     continuous batching, but outputs will be generated from the wrong context.                                                                                   
  2. /C:/Users/subha/Projects/helios/scheduler/scheduler.py:82: the scheduler holds _lock while running _step(), including model prefill() and decode_step().     
     Those are blocking CPU/GPU calls, so submit() and cancel() cannot acquire the lock during generation. In practice, cancellation will not interrupt a long    
     prefill/decode, and new API requests can stall behind inference work.                                                                                        
  3. /C:/Users/subha/Projects/helios/scheduler/fcfs.py:39: memory admission uses req.max_tokens, not actual prompt tokens plus generation capacity. A long prompt 
     with small max_tokens can be admitted with too few pages, while a short prompt with large max_tokens can over-reserve. This makes the memory accounting      
     misleading and can admit requests that exceed the intended KV budget.                                                                                        
  4. /C:/Users/subha/Projects/helios/api/models.py:6 and /C:/Users/subha/Projects/helios/scheduler/scheduler.py:124: max_tokens has no lower-bound validation.    
     max_tokens=0 or negative values are accepted; the scheduler still runs prefill and samples a first token before completing. That means invalid requests      
     consume inference work and have inconsistent semantics.                                                                                                      
  5. /C:/Users/subha/Projects/helios/api/server.py:84: endpoints assume app.state.scheduler exists. If someone runs uvicorn api.server:app directly, /v1/chat/    
     completions and /v1/metrics return a server error instead of a controlled startup/configuration error. main.py injects the scheduler, but the API module     
     itself is not safe to serve independently.     