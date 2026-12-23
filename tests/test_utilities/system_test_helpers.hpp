#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

#include <Eigen/Dense>
#include <Kokkos_Core.hpp>

#include "model/model.hpp"
#include "solver/condition_system.hpp"
#include "state/calculate_displacement.hpp"
#include "state/clone_state.hpp"
#include "state/copy_state_data.hpp"
#include "step/assemble_system.hpp"
#include "step/predict_next_state.hpp"
#include "step/reset_constraints.hpp"
#include "step/step_parameters.hpp"
#include "step/update_constraint_prediction.hpp"
#include "step/update_state_prediction.hpp"

namespace kynema_fmb::tests {

/**
 * @brief Converts a CRS matrix, given as its row map, column indices, and values, to a dense matrix
 *
 * @details The views may live in any memory space; they are copied to the host first. Works with
 * the graph and value arrays from `solver.A` and with the value arrays in `SystemMatrices`, which
 * share the solver's graph.
 *
 * @param num_cols Number of columns; defaults to the number of rows (square matrix)
 */
template <typename RowMapType, typename ColIndicesType, typename ValuesType>
inline Eigen::MatrixXd ToDenseMatrix(
    const RowMapType& row_map, const ColIndicesType& col_indices, const ValuesType& values,
    Eigen::Index num_cols = -1
) {
    const auto host_row_map = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, row_map);
    const auto host_cols = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, col_indices);
    const auto host_values = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, values);

    const auto num_rows = static_cast<Eigen::Index>(host_row_map.extent(0)) - 1;
    if (num_cols < 0) {
        num_cols = num_rows;
    }

    Eigen::MatrixXd dense = Eigen::MatrixXd::Zero(num_rows, num_cols);
    for (Eigen::Index row = 0; row < num_rows; ++row) {
        const auto r = static_cast<size_t>(row);
        for (auto j = host_row_map(r); j < host_row_map(r + 1); ++j) {
            dense(row, static_cast<Eigen::Index>(host_cols(j))) += host_values(j);
        }
    }
    return dense;
}

/// @brief Converts a KokkosSparse CRS matrix (e.g. `solver.A`) to a dense matrix
template <typename CrsMatrixType>
inline Eigen::MatrixXd ToDenseMatrix(const CrsMatrixType& matrix) {
    return ToDenseMatrix(
        matrix.graph.row_map, matrix.graph.entries, matrix.values,
        static_cast<Eigen::Index>(matrix.numCols())
    );
}

/// @brief Converts a rank-1 view or the first column of a rank-2 view (e.g. `solver.b`) to a vector
template <typename ViewType>
inline Eigen::VectorXd ToDenseVector(const ViewType& view) {
    const auto host_view = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, view);
    const auto n = host_view.extent(0);
    Eigen::VectorXd dense(static_cast<Eigen::Index>(n));
    for (auto i = 0UL; i < n; ++i) {
        if constexpr (ViewType::rank() == 1) {
            dense(static_cast<Eigen::Index>(i)) = host_view(i);
        } else {
            dense(static_cast<Eigen::Index>(i)) = host_view(i, 0);
        }
    }
    return dense;
}

/// @brief Dense copy of an assembled system
struct DenseSystem {
    Eigen::MatrixXd A;       ///< Iteration matrix
    Eigen::VectorXd b;       ///< Unconditioned residual [R; Φ]
    size_t num_system_dofs;  ///< Node DOFs; rows/cols at and above this index are constraint rows
};

/**
 * @brief Finite-difference iteration matrix: the derivative of the assembled residual with respect
 * to the Newton update
 *
 * @details Each column j is a central difference. A perturbation ±ε e_j is applied to the current
 * state and λ the same way the Newton loop in `SolveStep` applies a solution
 * (`UpdateStatePrediction` then `UpdateConstraintPrediction`), and `step::AssembleSystem`
 * re-evaluates b = [R; Φ]. The state and λ are restored before every perturbation and on return,
 * so the caller's base point is unchanged (solver.A, solver.b, and solver.x are left holding the
 * last perturbed values).
 *
 * @param conditioned If false, returns the unconditioned Jacobian J = ∂b/∂x, the form produced by
 * `ExtractSystemMatrices`. If true, follows the conditioning in `SolveSystem`: the perturbation is
 * treated as the linear-solver solution y and passed through `solver::UnconditionSolution` before
 * the update, and the node rows of b are passed through `solver::ConditionR` after assembly. The
 * result is ∂(conditioned b)/∂y, the matrix `solver.A` that the linear solver sees.
 *
 * Base point: every perturbed evaluation recomputes q = q_prev ⊕ h·q_delta (`UpdateStatePrediction`
 * always ends with `CalculateDisplacement`), so the caller's q is never evaluated directly. The
 * finite difference is centred on q_prev ⊕ h·q_delta, and only q_prev, q_delta, v, vd, and λ
 * define it. For the result to be comparable with matrices assembled at the caller's state, q must
 * already equal q_prev ⊕ h·q_delta (e.g. by applying a zero Newton update first); otherwise this
 * throws `std::invalid_argument`. Callers must also zero any constraint views that
 * `ResetConstraints` would normally reset.
 */
template <typename DeviceType>
inline Eigen::MatrixXd FiniteDifferenceIterationMatrix(
    StepParameters parameters, Solver<DeviceType>& solver, Elements<DeviceType>& elements,
    State<DeviceType>& state, Constraints<DeviceType>& constraints, bool conditioned,
    double epsilon = 1.e-6
) {
    using RangePolicy = Kokkos::RangePolicy<typename DeviceType::execution_space>;

    const auto base_state = CloneState(state);

    // Check that q is the point the finite difference is centred on
    {
        auto centre = CloneState(state);
        Kokkos::parallel_for(
            "CalculateDisplacement", RangePolicy(0, state.num_system_nodes),
            state::CalculateDisplacement<DeviceType>{
                parameters.h, centre.q_delta, centre.q_prev, centre.q
            }
        );
        const auto host_centre_q =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, centre.q);
        const auto host_q = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, state.q);
        for (auto node = 0UL; node < state.num_system_nodes; ++node) {
            for (auto component = 0UL; component < 7UL; ++component) {
                if (std::abs(host_q(node, component) - host_centre_q(node, component)) > 1.e-12) {
                    throw std::invalid_argument(
                        "FiniteDifferenceIterationMatrix: state.q does not equal "
                        "q_prev ⊕ h·q_delta at node " +
                        std::to_string(node) + ", component " + std::to_string(component) +
                        "; apply a zero Newton update before calling"
                    );
                }
            }
        }
    }

    auto base_lambda = Kokkos::create_mirror(constraints.lambda);
    Kokkos::deep_copy(base_lambda, constraints.lambda);

    const auto restore = [&]() {
        CopyStateData(state, base_state);
        Kokkos::deep_copy(constraints.lambda, base_lambda);
    };

    const auto num_dofs = static_cast<Eigen::Index>(solver.num_dofs);
    auto host_x = Kokkos::create_mirror(solver.x);
    const auto residual_with_update = [&](Eigen::Index dof, double delta) {
        restore();
        Kokkos::deep_copy(host_x, 0.);
        host_x(static_cast<size_t>(dof), 0) = delta;
        Kokkos::deep_copy(solver.x, host_x);
        if (conditioned) {
            Kokkos::parallel_for(
                "UnconditionSolution", RangePolicy(0, solver.num_dofs - solver.num_system_dofs),
                solver::UnconditionSolution<DeviceType>{
                    solver.num_system_dofs, parameters.conditioner, solver.x
                }
            );
        }
        step::UpdateStatePrediction(parameters, solver, state);
        step::UpdateConstraintPrediction(solver, constraints);
        step::AssembleSystem(parameters, solver, elements, state, constraints);
        if (conditioned) {
            Kokkos::parallel_for(
                "ConditionR", RangePolicy(0, solver.num_system_dofs),
                solver::ConditionR<DeviceType>{parameters.conditioner, solver.b}
            );
        }
        return ToDenseVector(solver.b);
    };

    Eigen::MatrixXd jacobian(num_dofs, num_dofs);
    for (Eigen::Index dof = 0; dof < num_dofs; ++dof) {
        jacobian.col(dof) =
            (residual_with_update(dof, epsilon) - residual_with_update(dof, -epsilon)) /
            (2. * epsilon);
    }
    restore();
    return jacobian;
}

}  // namespace kynema_fmb::tests
