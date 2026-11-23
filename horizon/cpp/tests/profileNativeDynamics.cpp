#include "horizon/pinocchio_robot.h"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/parsers/urdf.hpp>

using namespace horizon::ilqr;
using namespace horizon::kinematics;
int main(int argc, char **argv)
{
    if (argc != 2)
    {
        return 2;
    }
    auto model = std::make_shared<pinocchio::Model>();
    // Spot's URDF already declares its floating-base joint.
    pinocchio::urdf::buildModel(argv[1], *model);
    auto space = std::make_shared<PinocchioConfiguration>(model);
    PinocchioRobotFunction aba(model, space, RobotQuantity::ForwardDynamics);
    PinocchioContactDynamics contact(model, space,
                                     {{model->frames.back().name, 6}});
    Vector input(aba.inputSize());
    input.head(model->nq) =
        pinocchio::integrate(*model, pinocchio::neutral(*model),
                             Vector::LinSpaced(model->nv, -.1, .2));
    input.segment(model->nq, model->nv) = Vector::LinSpaced(model->nv, -.2, .3);
    input.tail(model->nv) = Vector::LinSpaced(model->nv, -.5, .8);
    double checksum = 0;
    std::cout << std::setprecision(12)
              << "kernel,sample,ns_per_call,checksum\n";
    auto measure =
        [&](const char *name, TangentFunction &function, bool derivatives)
    {
        Vector value(function.outputSize());
        Matrix jac(function.outputSize(),
                   function.tangentInputSpace().tangentSize());
        auto call = [&]
        {
            if (derivatives)
            {
                function.valueAndTangentLinearization(input, value, jac);
            }
            else
            {
                function.evaluate(input, value);
            }
            checksum += value.squaredNorm();
        };
        for (int i = 0; i < 100; ++i)
        {
            call();
        }
        for (int sample = 0; sample < 7; ++sample)
        {
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 2000; ++i)
            {
                call();
            }
            const auto elapsed = std::chrono::duration<double, std::nano>(
                                     std::chrono::steady_clock::now() - start)
                                     .count();
            std::cout << name << ',' << sample << ',' << elapsed / 2000 << ','
                      << checksum << '\n';
        }
    };
    measure("aba_value", aba, false);
    measure("aba_combined", aba, true);
    measure("contact_value", contact, false);
    measure("contact_combined", contact, true);
}
