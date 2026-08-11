#include "inference.hpp"
#include <cmath>
#include <iostream>
using namespace mlinfer;
int run = 0, passed = 0;
void check(bool c, const char* n){++run; if(c){++passed; std::cout<<"  [PASS] "<<n<<"\n";} else std::cout<<"  [FAIL] "<<n<<"\n";}
bool approx(double a, double b){return std::fabs(a-b)<1e-9;}
int main(){
    std::cout<<"Running C++ inference tests...\n";
    check(approx(predict({2.0,-1.0,0.5},1.0,{1,2,4}),3.0),"linear predict");
    auto b=predict_batch({1.0,1.0},0.0,{{1,2},{3,4}});
    check(b.size()==2&&approx(b[0],3.0)&&approx(b[1],7.0),"batched predict");
    auto s=softmax({1.0,2.0,3.0});
    double t=0; for(double v:s)t+=v;
    check(approx(t,1.0),"softmax sums to 1");
    check(s[2]>s[1]&&s[1]>s[0],"softmax preserves order");
    check(argmax({0.1,0.7,0.2})==1,"argmax picks highest");
    std::cout<<"\n"<<passed<<"/"<<run<<" tests passed\n";
    return passed==run?0:1;
}
