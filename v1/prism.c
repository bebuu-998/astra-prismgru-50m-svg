// PrismGRU CPU decoder. Weights stay in their original row-major FP16 storage.
// One process serves multiple prompts. stdin and stdout carry little-endian
// int32 token IDs and float32 logits, respectively. EOF ends the worker.
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif

enum { W=16384, V=1536, D=320, H=640, N=20, COUNT=15337536 };
typedef uint16_t half;
static half *weights, *cursor, *word, *symbol;
typedef struct {half *w,*b; int in,out;} Linear;
typedef struct {half *scale,*bias;} Norm;
typedef struct {Linear in,rec;} Cell;
static Linear mix, start, stream, tint, expand, shrink, head;
static Norm planNorm, pre, post;
static Cell base, detail;
static float context[D], gain[H], shift[H], h1[H], h2[H];

static half *take(size_t n) {half *p=cursor; cursor+=n; return p;}
static Linear linear(int in,int out) {
    Linear l={0};
    l.w=take(in*out); l.b=take(out); l.in=in; l.out=out;
    return l;
}
static Norm norm(void) {
    Norm n;
    n.scale=take(H); n.bias=take(H);
    return n;
}
static Cell cell(void) {
    Cell c;
    c.in.in=c.rec.in=H;
    c.in.out=c.rec.out=3*H;
    c.in.w=take(3*H*H); c.rec.w=take(3*H*H);
    c.in.b=take(3*H); c.rec.b=take(3*H);
    return c;
}
static int load(const char *file) {
    FILE *f=fopen(file,"rb");
    if(!f) return 0;
    cursor=weights=(half*)malloc(COUNT*sizeof(half));
    if(!weights || fread(weights,sizeof(half),COUNT,f)!=COUNT || fgetc(f)!=EOF) return 0;
    fclose(f);
    word=take(W*D);
    mix=linear(D,H); planNorm=norm();
    start=linear(H,2*H); stream=linear(H,D); tint=linear(H,2*H);
    symbol=take(V*D);
    base=cell(); detail=cell(); pre=norm();
    expand=linear(H,2*H); shrink=linear(2*H,H); post=norm(); head=linear(H,V);
    return (cursor-weights)==COUNT;
}
static inline __m256 wide(const half *w) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)w));
}
static inline float reduce(__m256 x) {
    __m128 q=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    q=_mm_add_ps(q,_mm_movehl_ps(q,q));
    return _mm_cvtss_f32(_mm_add_ss(q,_mm_shuffle_ps(q,q,1)));
}
static void project(Linear l,const float *restrict x,float *restrict y) {
    const half *w=l.w;
    for(int i=0;i<l.out;i++,w+=l.in) {
        __m256 a=_mm256_setzero_ps(),b=a,c=a,d=a;
        for(int j=0;j<l.in;j+=32) {
            a=_mm256_fmadd_ps(wide(w+j),_mm256_loadu_ps(x+j),a);
            b=_mm256_fmadd_ps(wide(w+j+8),_mm256_loadu_ps(x+j+8),b);
            c=_mm256_fmadd_ps(wide(w+j+16),_mm256_loadu_ps(x+j+16),c);
            d=_mm256_fmadd_ps(wide(w+j+24),_mm256_loadu_ps(x+j+24),d);
        }
        y[i]=reduce(_mm256_add_ps(_mm256_add_ps(a,b),_mm256_add_ps(c,d)))+_cvtsh_ss(l.b[i]);
    }
}
static void normalize(Norm n,float *x) {
    float u=0,v=0;
    for(int i=0;i<H;i++) u+=x[i];
    u/=H;
    for(int i=0;i<H;i++) v+=(x[i]-u)*(x[i]-u);
    float inv=1.f/sqrtf(v/H+1e-5f);
    for(int i=0;i<H;i++) x[i]=(x[i]-u)*inv*_cvtsh_ss(n.scale[i])+_cvtsh_ss(n.bias[i]);
}
static inline float sigmoid(float x) {return 1.f/(1.f+expf(-x));}
static void plan(const int32_t *ids) {
    float pool[D]={0},x[H],p[2*H];
    for(int k=0;k<N;k++) {
        if(ids[k]<=0 || ids[k]>=W) continue;
        float a=k==0?.45f:1.f/(1+.16f*k);
        for(int j=0;j<D;j++) pool[j]+=a*_cvtsh_ss(word[ids[k]*D+j]);
    }
    project(mix,pool,x);
    for(int i=0;i<H;i++) x[i]*=sigmoid(x[i]);
    normalize(planNorm,x);
    project(start,x,p);
    for(int i=0;i<H;i++) {h1[i]=tanhf(p[i]); h2[i]=tanhf(p[H+i]);}
    project(stream,x,context);
    project(tint,x,p);
    for(int i=0;i<H;i++) {gain[i]=1.f+.5f*tanhf(p[i]); shift[i]=p[H+i];}
}
static void step(const Cell *cell,const float *x,float *h) {
    float a[3*H],b[3*H];
    project(cell->in,x,a); project(cell->rec,h,b);
    for(int i=0;i<H;i++) {
        float r=sigmoid(a[i]+b[i]), z=sigmoid(a[i+H]+b[i+H]);
        float n=tanhf(a[i+2*H]+r*b[i+2*H]);
        h[i]=n+z*(h[i]-n);
    }
}
static void decode(int id,float *logits) {
    float x[H],z[H],f[2*H];
    for(int i=0;i<D;i++) {x[i]=_cvtsh_ss(symbol[id*D+i]); x[D+i]=context[i];}
    step(&base,x,h1);
    for(int i=0;i<H;i++) x[i]=h1[i]*gain[i]+shift[i];
    step(&detail,x,h2);
    for(int i=0;i<H;i++) z[i]=h2[i]+.5f*h1[i];
    normalize(pre,z);
    project(expand,z,f);
    for(int i=0;i<2*H;i++) f[i]*=sigmoid(f[i]);
    project(shrink,f,x);
    for(int i=0;i<H;i++) z[i]+=x[i];
    normalize(post,z);
    project(head,z,logits);
}
int main(int argc,char **argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
#endif
    if(argc!=2 || !load(argv[1])) return 2;
    int32_t n=COUNT,id,ids[N];
    float logits[V];
    fwrite(&n,sizeof(n),1,stdout); fflush(stdout);
    while(fread(&id,sizeof(id),1,stdin)==1) {
        if(id==-1) {
            if(fread(ids,sizeof(int32_t),N,stdin)!=N) return 3;
            plan(ids);
            continue;
        }
        if(id<0 || id>=V) return 4;
        decode(id,logits);
        if(fwrite(logits,sizeof(float),V,stdout)!=V || fflush(stdout)!=0) break;
    }
    free(weights);
    return 0;
}
