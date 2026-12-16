// Appended to the pinned colmap-wasm web.cc, one module per Worker.
#include "colmap/estimators/pose.h"
#include <emscripten/emscripten.h>
#include <array>
#include <climits>
#include <Eigen/LU>
#include <set>
#include <algorithm>
#include <cmath>
#include <map>
#include <vector>

namespace drift {
struct View {int id; std::array<uint8_t,128> descriptor;};
struct Map {
 std::vector<Eigen::Vector3d> points;
 std::vector<View> obs;
};
Map model;
double result[16]; // R[9], t[3], candidates, RMS, extraction ms, matching ms
std::vector<int> ids;
using V2=Eigen::Vector2d;
using V3=Eigen::Vector3d;

int solve(const std::vector<V2>& pixels,const std::vector<V3>& points,
          const std::vector<int>& indices,int w,int h,const double* k) {
 ids.clear();
 result[12]=pixels.size();
 if(pixels.size()<12)return 0;
 auto camera=Camera::CreateFromModelName(kInvalidCameraId,"PINHOLE",k[0],w,h);
 camera.params={k[0],k[1],k[2],k[3]};
 AbsolutePoseEstimationOptions opts;
 opts.ransac_options.max_error=4.;
 opts.ransac_options.min_num_trials=32;
 opts.ransac_options.max_num_trials=600;
 opts.ransac_options.confidence=.999;
 opts.ransac_options.random_seed=0;
 AbsolutePoseRefinementOptions refine;
 refine.max_num_iterations=20;
 Rigid3d pose; size_t n=0; std::vector<char> mask;
 if(!EstimateAbsolutePose(opts,pixels,points,&pose,&camera,&n,&mask)||n<10)return 0;
 if(!RefineAbsolutePose(refine,mask,pixels,points,&pose,&camera))return 0;
 const Eigen::Matrix3d R=pose.rotation().toRotationMatrix();
 const V3 t=pose.translation();
 double cost=0;
 V2 mean=V2::Zero();
 Eigen::Matrix2d mom=Eigen::Matrix2d::Zero();
 std::set<std::pair<int,int>> cells;
 for(size_t i=0;i<points.size();++i){
  V3 x=R*points[i]+t;
  if(!(x.z()>.05))continue;
  const V2 u(k[0]*x.x()/x.z()+k[2],k[1]*x.y()/x.z()+k[3]);
  double e=(u-pixels[i]).squaredNorm();
  if(!(e<9))continue;
  cost+=e;ids.push_back(indices[i]);
  mean+=pixels[i];mom+=pixels[i]*pixels[i].transpose();
  cells.emplace(int(pixels[i].x()/48),int(pixels[i].y()/48));
 }
 n=ids.size();
 if(n<10||n<.3*points.size()||cells.size()<5)return 0;
 mean/=double(n);mom=mom/double(n)-mean*mean.transpose();
 if(mom.determinant()<220*mom.trace()||cost/n>5.76)return 0;
 for(int i=0;i<3;i++){for(int j=0;j<3;j++)result[3*i+j]=R(i,j);result[9+i]=t[i];}
 result[13]=std::sqrt(cost/n);
 return int(n);
}
}
extern "C" {
EMSCRIPTEN_KEEPALIVE int dl_init(int n,const double* xyz,int m,const int* index,const uint8_t* descriptors){
 return Guard([&]{
  drift::Map tmp;
  if(n<12||m<12||m>8*n)return -1;
  for(int i=0;i<n;++i)tmp.points.emplace_back(xyz[3*i],xyz[3*i+1],xyz[3*i+2]);
  for(int i=0;i<m;++i){
   if(index[i]<0||index[i]>=n)return -1;
   drift::View v; v.id=index[i];
   std::copy_n(descriptors+128*i,128,v.descriptor.begin());
   tmp.obs.push_back(v);
  }
  drift::model=std::move(tmp);return n;
 });
}
EMSCRIPTEN_KEEPALIVE const double* dl_result(){return drift::result;}
EMSCRIPTEN_KEEPALIVE const int* dl_ids(){return drift::ids.data();}
EMSCRIPTEN_KEEPALIVE int dl_features(const float* kp,const uint8_t* desc,int count,int w,int h,const double* k){
 return Guard([&]{
  using namespace drift;
  if(count<0||count>100000||model.obs.empty()||w<=0||h<=0)return -1;
  double extracted=emscripten_get_now();
  result[14]=0;
  std::set<std::pair<int,int>> seen;
  std::vector<int> all;

  for(int i=0;i<count;i++)if(seen.emplace(int(kp[i*6]/4),int(kp[i*6+1]/4)).second)all.push_back(i);
  std::vector<int> query;
  const int limit=std::min(1100,int(all.size()));
  for(int i=0;i<limit;i++)query.push_back(all[i*all.size()/limit]);

  std::vector<std::map<int,int>> votes(model.points.size());
  for(const auto& v:model.obs){
   int first=INT_MAX,second=INT_MAX,which=-1;
   for(int q:query){
    auto d=desc+128*q;
    int sum=0;
    for(int j=0;j<128;j+=16){
     int block=0;
     for(int l=0;l<16;l++){int dif=int(v.descriptor[j+l])-int(d[j+l]);block+=dif*dif;}
     sum+=block;if(sum>=second)break;
    }
    if(sum<first){second=first;first=sum;which=q;}else if(sum<second)second=sum;
   }
   if(which>=0&&second!=INT_MAX&&first*16<second*9)votes[v.id][which]++;
  }
  std::vector<std::array<int,3>> choices;
  for(int i=0;i<int(votes.size());i++){
   int mx=0,which=-1;
   for(auto [q,num]:votes[i]){
    if(num>mx){mx=num;which=q;}else if(num==mx)which=-1;
   }
   if(which>=0)choices.push_back({-mx,i,which});
  }
  std::sort(choices.begin(),choices.end());
  std::vector<V2> pixels;std::vector<V3> points;std::vector<int> indices;std::set<int> used;
  for(auto c:choices)if(used.insert(c[2]).second){
   int j=6*c[2];pixels.emplace_back(kp[j],kp[j+1]);
   points.push_back(model.points[c[1]]);indices.push_back(c[1]);
  }
  result[15]=emscripten_get_now()-extracted;
  return solve(pixels,points,indices,w,h,k);
 });
}
EMSCRIPTEN_KEEPALIVE int dl_frame(const uint8_t* rgba,int w,int h,const double* k){
 return Guard([&]{
  using namespace drift;
  if(model.obs.empty()||w<=0||h<=0||w>2048||h>2048)return -1;
  double start=emscripten_get_now();
  std::vector<uint8_t> rgb(w*h*3);
  for(int j=0;j<w*h;j++)std::copy_n(rgba+j*4,3,&rgb[j*3]);
  int count=cw_extract(rgb.data(),w,h);
  if(count<0)return -1;
  double extracted=emscripten_get_now();
  int n=dl_features(cw_keypoints(),cw_descriptors(),count,w,h,k);
  result[14]=extracted-start;
  return n;
 });
}
}
