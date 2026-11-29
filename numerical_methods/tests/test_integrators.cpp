#include "../integrators.hpp"
#include <cassert>
#include <iostream>

// Test the autonomous scalar problem y'=y with known solution exp(t).
// All five fields use the same scalar ODE; the controller's norm is unchanged.
struct TestState { double r, theta, phi, pr, ptheta; };
using namespace expm;
static void rhs(const TestState& s, TestState& d) { d=s; }
static void rk4(TestState& s,double h) {
    const double factor=1+h+h*h/2+h*h*h/6+h*h*h*h/24;
    for(auto p:error_fields<TestState>) s.*p*=factor;
}
template<Method m> void test() {
    Options o{"test","",m}; o.rtol=1e-10; o.atol=1e-12;
    o.h_initial=1; o.h_max=1; o.h_min=1e-12;
    Adaptive<TestState> integrator(o);
    TestState s{1,1,1,1,1}; Counts c;
    // Tight tolerance forces rejection of the large initial step.
    assert(integrator.advance<m>(s,o,c,rhs,rk4));
    assert(c.accepted==1 && c.rejected>0 && c.rhs>0 && s.r>1);
    // Fixed interval test: loose tolerance, one step, then FSAL second step.
    o.rtol=1; o.atol=1; o.h_initial=0.1; o.h_min=0.1; o.h_max=0.1;
    Adaptive<TestState> fixed(o); TestState z{1,1,1,1,1}; Counts d;
    assert(fixed.advance<m>(z,o,d,rhs,rk4));
    assert(fixed.advance<m>(z,o,d,rhs,rk4));
    assert(std::abs(z.r-std::exp(0.2))<1e-7);
    assert(d.accepted==2 && d.rejected==0);
    if constexpr(m==Method::Doubling) assert(d.rhs==24);
    if constexpr(m==Method::RK45) assert(d.rhs==13);
}
int main() {
    static_assert(profile);
    test<Method::Doubling>(); test<Method::RK45>();
    std::cout << "Integrator tests passed (analytic ODE, rejection, FSAL counts).\n";
}
