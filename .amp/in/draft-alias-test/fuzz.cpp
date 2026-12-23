#include "llama-impl.h"
#include "llama-kv-cells.h"
#undef LLAMA_ATTRIBUTE_NOINLINE
#include "/tmp/cells/old2.h"
#include <random>
#include <cstdio>
#define CHECK(x) do { if(!(x)) { printf("FAIL seed %d step %d op %d: %s line %d\n",seed,step,op,#x,__LINE__); exit(1);} } while(0)
int main(int c,char**v){ int nseed=atoi(v[1]); long nal=0, nchk=0;
 for(int seed=0;seed<nseed;seed++){ std::mt19937 g(seed); auto R=[&](int n){return (int)(g()%n);};
  const int N=64+R(80), S=5; llama_kv_cells a; old_kv_cells b; a.resize(N); b.resize(N);
  struct snap{std::vector<uint32_t> ids; llama_kv_cells a; old_kv_cells b;}; std::vector<snap> sn;
  for(int step=0;step<300;step++){ int op=R(12); 
   auto pr=[&](int&p0,int&p1){ p0=R(4)?R(50):0; p1=R(3)?p0+R(30):1000000; };
   int p0,p1; pr(p0,p1); int s=R(S), d=R(S);
   if(op<=2){ // decode a few tokens, maybe to several seqs
     int n=1+R(5); for(int k=0;k<n;k++){ int i=R(N); if(!a.is_empty(i)){ if(R(4)) continue; a.rm(i); b.rm(i);} 
       int p= R(5)? b.seq_pos_max(s)+1 : R(50); a.pos_set(i,p); b.pos_set(i,p);
       llama_kv_cell_ext e; e.tok=R(1000); a.ext_set(i,e); old_kv_cell_ext f; f.tok=e.tok; b.ext_set(i,f);
       for(int q=0;q<S;q++) if(q==s||!R(4)){ a.seq_add(i,q); b.seq_add(i,q);} } }
   else if(op<=5){ if(s!=d){ if(R(3)){CHECK(a.seq_rm(d,0,1000000)==b.seq_rm(d,0,1000000)); if(R(2)){p0=0;p1=1000000;}} a.seq_cp(s,d,p0,p1); b.seq_cp(s,d,p0,p1);} }
   else if(op<=7){ CHECK(a.seq_rm(s,p0,p1)==b.seq_rm(s,p0,p1)); }
   else if(op==8){ if(!R(6)) for(int i=0;i<N;i++) CHECK(a.seq_keep(i,s)==b.seq_keep(i,s)); }
   else if(op==9){ if(!R(4)) { int dl=R(9)-4; for(int i=0;i<N;i++) if(!b.is_empty(i)&&b.seq_has(i,s)&&b.pos_in(i,p0,p1)){ CHECK(a.pos_add(i,dl)==b.pos_add(i,dl)); } a.reset_shift(); b.reset_shift(); } }
   else if(op==10){ snap x; for(int i=0;i<N;i++) if(!R(4)) x.ids.push_back(i); x.a=a.cp(x.ids); x.b=b.cp(x.ids); sn={x}; }
   else if(op==11){ if(!sn.empty()){ a.set(sn[0].ids,sn[0].a); b.set(sn[0].ids,sn[0].b);} }
   // queries, few of them per step so that aliases survive
   CHECK(a.get_used()==b.get_used()); CHECK(a.used_max_p1()==b.used_max_p1());
   for(int q=0;q<S;q++){ CHECK(a.seq_pos_min(q)==b.seq_pos_min(q)); CHECK(a.seq_pos_max(q)==b.seq_pos_max(q)); }
   for(int i=0;i<N;i++){ CHECK(a.is_empty(i)==b.is_empty(i)); if(b.is_empty(i)) continue; CHECK(a.pos_get(i)==b.pos_get(i)); CHECK(a.seq_get_all(i)==b.seq_get_all(i)); CHECK(a.seq_count(i)==b.seq_count(i)); CHECK(a.ext_get(i).tok==b.ext_get(i).tok);
     if(b.seq_count(i)==1) CHECK(a.seq_get(i)==b.seq_get(i)); for(int q=0;q<S;q++) CHECK(a.seq_has(i,q)==b.seq_has(i,q)); }
   if(!R(3)){ llama_kv_rows_slice x; old_kv_rows_slice y; int root=R(S); for(int q=0;q<S;q++) if(q==root||!R(2)){x.seq_ids.push_back(q);y.seq_ids.push_back(q);} x.p_min=y.p_min=R(2)?-1:R(40);
     if(x.seq_ids.size()==1&&R(4)) goto next; 
     { auto n=a.get_seq_cells_count(x); CHECK(n==b.get_seq_cells_count(y)); std::vector<int32_t> u(n+7),w(n+7); a.get_seq_cells({x},u.data(),n+7); b.get_seq_cells({y},w.data(),n+7);
       if(x.seq_ids.size()==1) CHECK(u==w); for(size_t k=0;k<n+7;k++) CHECK((u[k]<0)==(k>=n)); std::sort(u.begin(),u.end()); std::sort(w.begin(),w.end()); CHECK(u==w); nchk++; } }
   next:
   if(!R(12)){ int q=R(S); CHECK(a.seq_pos_get(q)==b.seq_pos_get(q)); CHECK(a.seq_pos_tok_le(q,p0)==b.seq_pos_tok_le(q,p0)); }
  } }
 printf("ok %d seeds, %ld row lists\n",nseed,nchk); }
