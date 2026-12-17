// Prism 50M: row-major PyTorch FP16 weights, FMA accumulation in FP32.
#include <omp.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif


enum { W=32768,V=2048,D=384,H=320,N=160,P=2688,COUNT=50538240 };
typedef uint16_t half;
typedef struct {half *w,*b; int in,out;} Linear;
typedef struct {half *scale,*bias; int n;} Norm;
typedef struct {Linear in,rec;} Cell;
static half *weights, *cursor, *word, *symbol;
static Linear mix, refine, film, expand, shrink, head;
static Norm first,last,pre,post;
static Cell encoder[3][2],decoder[3];
static float states[3][3][H], buffers[2][N][2*D];

static half *take(size_t n) {half *p=cursor; cursor+=n; return p;}
static Linear linear(int in,int out) {
    Linear l={0};
    l.w=take(in*out); l.b=take(out); l.in=in; l.out=out;
    return l;
}

static Norm norm(int n) {
    Norm z;
    z.scale=take(n); z.bias=take(n); z.n=n;
    return z;
}
static Cell cell(int in,int h) {
    Cell c;
    c.in.in=in; c.rec.in=h;
    c.in.out=c.rec.out=3*h;
    c.in.w=take(3*h*in); c.rec.w=take(3*h*h);
    c.in.b=take(3*h); c.rec.b=take(3*h);
    return c;
}
static int load(const char *file) {
    FILE *f=fopen(file,"rb");
    if(!f) return 0;
    weights=cursor=(half*)malloc(COUNT*sizeof(half));
    if(!weights || fread(weights,sizeof(half),COUNT,f)!=COUNT || fgetc(f)!=EOF) return 0;
    fclose(f);
    word=take(W*D);
    for(int i=0;i<3;i++) for(int d=0;d<2;d++) encoder[i][d]=cell(i?2*D:D,D);
    mix=linear(12*D,P); first=norm(P); refine=linear(P,P); last=norm(P);
    film=linear(P,9*H); symbol=take(V*H);
    for(int i=0;i<3;i++) decoder[i]=cell(H,H);
    pre=norm(H); expand=linear(H,512); shrink=linear(512,H); post=norm(H); head=linear(H,V);
    return cursor-weights==COUNT;
}
static inline __m256 wide(const half *w) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)w));
}
static inline float reduce(__m256 x) {
    __m128 q=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    q=_mm_add_ps(q,_mm_movehl_ps(q,q));
    return _mm_cvtss_f32(_mm_add_ss(q,_mm_shuffle_ps(q,q,1)));
}
static void project(const Linear *l,const float *restrict x,float *restrict y) {
    #pragma omp parallel for schedule(static)
    for(int i=0;i<l->out;i++) {
        const half *w=l->w+i*l->in;
        __m256 a=_mm256_setzero_ps(),b=a,c=a,d=a;
        for(int j=0;j<l->in;j+=32) {
            a=_mm256_fmadd_ps(wide(w+j),_mm256_loadu_ps(x+j),a);
            b=_mm256_fmadd_ps(wide(w+j+8),_mm256_loadu_ps(x+j+8),b);
            c=_mm256_fmadd_ps(wide(w+j+16),_mm256_loadu_ps(x+j+16),c);
            d=_mm256_fmadd_ps(wide(w+j+24),_mm256_loadu_ps(x+j+24),d);
        }
        y[i]=reduce(_mm256_add_ps(_mm256_add_ps(a,b),_mm256_add_ps(c,d)))+_cvtsh_ss(l->b[i]);
    }
}

static void normalize(Norm n,float *x) {
    float u=0,v=0;
    for(int i=0;i<n.n;i++) u+=x[i];
    u/=n.n;
    for(int i=0;i<n.n;i++) v+=(x[i]-u)*(x[i]-u);
    float inv=1.f/sqrtf(v/n.n+1e-5f);
    for(int i=0;i<n.n;i++) x[i]=(x[i]-u)*inv*_cvtsh_ss(n.scale[i])+_cvtsh_ss(n.bias[i]);
}
static inline float sigmoid(float x) {return 1.f/(1.f+expf(-x));}

static void step(const Cell *c,const float *x,float *h) {
    float a[3*D],b[3*D];
    int k=c->rec.in;
    project(&c->in,x,a); project(&c->rec,h,b);
    for(int i=0;i<k;i++) {
        float r=sigmoid(a[i]+b[i]), z=sigmoid(a[i+k]+b[i+k]);
        float n=tanhf(a[i+2*k]+r*b[i+2*k]);
        h[i]=n+z*(h[i]-n);
    }
}
static void plan(const int32_t *ids,const int32_t *masks) {
    for(int t=0;t<N;t++) {
        for(int j=0;j<D;j++) buffers[0][t][j]=_cvtsh_ss(word[ids[t]*D+j]);
    }
    for(int i=0;i<3;i++) for(int d=0;d<2;d++) {
        float h[D]={0};
        for(int j=0;j<N;j++) {
            int t=d?N-1-j:j;
            step(&encoder[i][d],buffers[i%2][t],h);
            for(int k=0;k<D;k++) buffers[1-i%2][t][d*D+k]=h[k];
        }
    }
    float slots[12*D]={0},p[P],q[P],coeff[9*H];
    for(int s=0;s<6;s++) {
        float *slot=slots+s*2*D;
        int n=0;
        for(int t=0;t<N;t++) if(masks[t]&(1<<s)) {
            for(int j=0;j<2*D;j++) slot[j]+=buffers[1][t][j];
            n++;
        }
        if(n) for(int j=0;j<2*D;j++) slot[j]/=n;
    }
    project(&mix,slots,p); normalize(first,p);
    project(&refine,p,q);
    for(int j=0;j<P;j++) p[j]+=q[j]*sigmoid(q[j]);
    normalize(last,p); project(&film,p,coeff);
    for(int i=0;i<3;i++) for(int j=0;j<H;j++) {
        const float *a=coeff+3*i*H;
        states[i][0][j]=tanhf(a[j]);
        states[i][1][j]=1.f+.5f*tanhf(a[H+j]);
        states[i][2][j]=a[2*H+j];
    }
}
static void decode(int id,float *logits) {
    float z[H],x[H],f[512];
    for(int j=0;j<H;j++) z[j]=_cvtsh_ss(symbol[id*H+j]);
    for(int i=0;i<3;i++) {
        float (*s)[H]=states[i];
        for(int j=0;j<H;j++) x[j]=z[j]*s[1][j]+s[2][j];
        step(&decoder[i],x,s[0]);
        for(int j=0;j<H;j++) z[j]=s[0][j]+(i?.5f*z[j]:0.f);
    }
    normalize(pre,z); project(&expand,z,f);
    for(int i=0;i<512;i++) f[i]*=sigmoid(f[i]);
    project(&shrink,f,x);
    for(int i=0;i<H;i++) z[i]+=x[i];
    normalize(post,z); project(&head,z,logits);
}
int main(int argc,char **argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
#endif
    if(argc!=2 || !load(argv[1])) return 2;
    int threads=getenv("PRISM_THREADS")?atoi(getenv("PRISM_THREADS")):1;
    omp_set_dynamic(0);
    omp_set_num_threads(threads>=1 && threads<=32?threads:1);
    int32_t n=COUNT,id,ids[2*N];
    float logits[V];
    fwrite(&n,sizeof(n),1,stdout); fflush(stdout);
    while(fread(&id,sizeof(id),1,stdin)==1) {
        if(id==-1) {
            if(fread(ids,sizeof(int32_t),2*N,stdin)!=2*N) return 3;
            for(int i=0;i<N;i++) if(ids[i]<0 || ids[i]>=W) return 5;
            plan(ids,ids+N);
            continue;
        }
        if(id<0 || id>=V) return 4;
        decode(id,logits);
        if(fwrite(logits,sizeof(float),V,stdout)!=V || fflush(stdout)!=0) break;
    }
    free(weights);
    return 0;
}


