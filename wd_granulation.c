/* Procedural convection cells: domain-warped, size-weighted Voronoi with hashed seeds, so the pattern never tiles.
   x,y in units of the mean cell width; writes an unnormalised brightness (wd_granulation.py maps it to temperature). */
#include <math.h>
#include <stdint.h>
static inline uint32_t H(int32_t x,int32_t y,uint32_t s){uint32_t h=(uint32_t)x*0x8da6b343u^(uint32_t)y*0xd8163841u^s*0xcb1ab31fu;h^=h>>16;h*=0x7feb352du;h^=h>>15;h*=0x846ca68bu;h^=h>>16;return h;}
static inline double U(int32_t x,int32_t y,uint32_t s){return H(x,y,s)*(1./4294967296.);}
static double N(double x,double y,uint32_t s){double fx=floor(x),fy=floor(y),u=x-fx,v=y-fy;int i=fx,j=fy;u=u*u*u*(u*(6*u-15)+10);v=v*v*v*(v*(6*v-15)+10);
  double a=U(i,j,s),b=U(i+1,j,s),c=U(i,j+1,s),d=U(i+1,j+1,s);return 2*(a+(b-a)*u+(c-a)*v+(a-b-c+d)*u*v)-1;}
static double fbm(double x,double y,uint32_t s,int n){double a=.5,r=0;for(int k=0;k<n;k++){r+=a*N(x,y,s+k);double t=1.6*x-1.2*y+17.3;y=1.2*x+1.6*y-9.1;x=t;a*=.5;}return r;}
static inline double ss(double a,double b,double t){t=(t-a)/(b-a);t=t<0?0:t>1?1:t;return t*t*(3-2*t);}
static double gran(double x,double y){
  double px=x+.55*fbm(x*.8,y*.8,11,2)+.20*fbm(x*2.4,y*2.4,21,2),py=y+.55*fbm(x*.8+5.2,y*.8+1.3,31,2)+.20*fbm(x*2.4,y*2.4,41,2);
  int i0=floor(px),j0=floor(py);double f1=9,f2=9,d1=0;int ci=0,cj=0;
  for(int j=j0-2;j<=j0+2;j++)for(int i=i0-2;i<=i0+2;i++){double dx=i+.5+.92*(U(i,j,1)-.5)-px,dy=j+.5+.92*(U(i,j,2)-.5)-py,r=sqrt(dx*dx+dy*dy),d=r-.42*U(i,j,3);
    if(d<f1){f2=f1;f1=d;d1=r;ci=i;cj=j;}else if(d<f2)f2=d;}
  double e=f2-f1,w=.62+.22*N(x*.7,y*.7,51),body=ss(-.10,w,e);                     /* soft dark lanes of varying width, domed cells */
  double b=.66+.34*(U(ci,cj,4)-.5)+.34*fbm(x*1.5,y*1.5,61,3);                     /* cell brightness, uneven interiors */
  if(U(ci,cj,5)>.85)b-=.25*ss(.34,.02,d1);                                       /* some cells open a dark centre */
  double lane=.10+.22*N(x*1.1,y*1.1,71);
  return lane+(b-lane)*body+.10*fbm(x*.23,y*.23,81,2);}
void granulation(const double*x,const double*y,float*out,long n){
  #pragma omp parallel for schedule(static,4096)
  for(long k=0;k<n;k++)out[k]=x[k]!=x[k]?0:gran(x[k],y[k]);}

/* Procedural reflection nebula: domain-warped fBm with ridged filaments. x,y in arcmin; out = density d (~0..1) and warm fraction. */
void nebula(const double*x,const double*y,float*out,long n){
  #pragma omp parallel for schedule(static,4096)
  for(long k=0;k<n;k++){double X=x[k]*.16,Y=y[k]*.16,a=X+1.3*fbm(X*.8+3.1,Y*.8,201,4),b=Y+1.3*fbm(X*.8,Y*.8+7.7,211,4);
    double c=.5+.75*fbm(a,b,221,7),g=0,A=.5,u=a*1.3+.5*b,v=b*1.7-.4*a;
    for(int i=0;i<6;i++){double r=1-fabs(N(u,v,231+i));g+=A*r*r*r;double t=1.6*u-1.2*v+4.7;v=1.2*u+1.6*v-2.9;u=t;A*=.5;}
    double d=ss(.22,1.0,c);out[2*k]=d*(.25+1.15*g*g);out[2*k+1]=ss(-.1,.45,fbm(X*.6+20,Y*.6-13,251,3));}}

/* The same cells in 3D, evaluated on a sphere (positions in cell widths): seamless over the whole star, no poles or seams. */
static inline double U3(int32_t x,int32_t y,int32_t z,uint32_t s){return H(x^(int32_t)(H(z,s,977)),y,s)*(1./4294967296.);}
static double N3(double x,double y,double z,uint32_t s){double fx=floor(x),fy=floor(y),fz=floor(z),u=x-fx,v=y-fy,w=z-fz,r=0;int i=fx,j=fy,k=fz;u=u*u*(3-2*u);v=v*v*(3-2*v);w=w*w*(3-2*w);
  for(int c=0;c<8;c++)r+=U3(i+(c&1),j+(c>>1&1),k+(c>>2),s)*((c&1)?u:1-u)*((c>>1&1)?v:1-v)*((c>>2)?w:1-w);return 2*r-1;}
static double fbm3(double x,double y,double z,uint32_t s,int n){double a=.5,r=0;for(int k=0;k<n;k++){r+=a*N3(x,y,z,s+k);x=x*2.03+11.7;y=y*2.03-5.3;z=z*2.03+3.9;a*=.5;}return r;}
void gransphere(const double*p,const double*unused,float*out,long n){
  #pragma omp parallel for schedule(dynamic,2048)
  for(long m=0;m<n;m++){double x=p[3*m],y=p[3*m+1],z=p[3*m+2];
    double q[3]={x+.55*fbm3(x*.8,y*.8,z*.8,11,2),y+.55*fbm3(x*.8,y*.8,z*.8,31,2),z+.55*fbm3(x*.8,y*.8,z*.8,41,2)};int c[3]={floor(q[0]),floor(q[1]),floor(q[2])};double f1=9,f2=9,b1=0;
    for(int k=c[2]-2;k<=c[2]+2;k++)for(int j=c[1]-2;j<=c[1]+2;j++)for(int i=c[0]-2;i<=c[0]+2;i++){
      double dx=i+.5-q[0],dy=j+.5-q[1],dz=k+.5-q[2];if(dx*dx+dy*dy+dz*dz>5.)continue;
      dx+=.92*(U3(i,j,k,1)-.5);dy+=.92*(U3(i,j,k,2)-.5);dz+=.92*(U3(i,j,k,6)-.5);double d=sqrt(dx*dx+dy*dy+dz*dz)-.42*U3(i,j,k,3);
      if(d<f1){f2=f1;f1=d;b1=U3(i,j,k,4);}else if(d<f2)f2=d;}
    double body=ss(-.10,.5+.18*N3(x*.7,y*.7,z*.7,51),f2-f1),b=.66+.34*(b1-.5)+.34*fbm3(x*1.5,y*1.5,z*1.5,61,3),lane=.10+.22*N3(x*1.1,y*1.1,z*1.1,71);out[m]=lane+(b-lane)*body;}}
