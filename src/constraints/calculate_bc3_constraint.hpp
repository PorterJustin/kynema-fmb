#pragma once

#include <Kokkos_Core.hpp>

namespace kynema_fmb::constraints {

/**
 * @brief Kernel for calculating the residual and system gradient for a Prescribed BC constraint
 * with three degrees of freedom
 */
template <typename DeviceType>
struct CalculateBC3Constraint {
    template <typename ValueType>
    using View = Kokkos::View<ValueType, DeviceType>;
    template <typename ValueType>
    using ConstView = typename View<ValueType>::const_type;

    KOKKOS_FUNCTION static void invoke(
        const ConstView<double[3]>& u_prescribed, const ConstView<double[7]>& node_u,
        const View<double[6]>& residual_terms, const View<double[6][6]>& target_gradient_terms
    ) {
        //----------------------------------------------------------------------
        // Residual Vector
        //----------------------------------------------------------------------

        // Phi(0:3) = u2 + X0 - u1 - R1*X0
        for (auto component = 0; component < 3; ++component) {
            residual_terms(component) = node_u(component) - u_prescribed(component);
        }

        //----------------------------------------------------------------------
        // Constraint Gradient Matrix
        //----------------------------------------------------------------------

        // B(0:3,0:3) = I
        for (auto component = 0; component < 3; ++component) {
            target_gradient_terms(component, component) = 1.;
        }
    }
};

}  // namespace kynema_fmb::constraints
