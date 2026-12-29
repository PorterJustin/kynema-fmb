#include <array>
#include <cmath>
#include <ranges>
#include <stdexcept>
#include <string>

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include "constraints/calculate_prescribed_bc_3DOF_constraint.hpp"
#include "create_view.hpp"
#include "model/model.hpp"
#include "step/extract_system_matrices.hpp"
#include "step/step.hpp"
#include "step/step_parameters.hpp"
#include "test_utilities/system_test_helpers.hpp"

namespace kynema_fmb::tests {

// One node held only by a 3-DOF prescribed BC: 3 node DOFs + 3 constraint rows.
// With no elements and λ = 0 after ResetConstraints, b = [0; u − u_p]. The rotations in u and u_p
// and the non-zero reference position must not affect the residual.
TEST(CalculatePrescribedBC3DOFConstraintTests, AssembledResidual) {
    const auto u = std::array{0.1, -0.2, 0.3, 1., 0., 0., 0.};
    const auto u_p = std::array{0.4, 0.5, -0.6, 0.8775825618903728, 0., 0.479425538604203, 0.};

    auto model = Model();
    model.SetGravity(0., 0., 0.);
    const auto node_id =
        model.AddNode().SetPosition(1., 2., 3., 1., 0., 0., 0.).SetDisplacement(u).Build();
    const auto bc_id = model.AddPrescribedBC3DOFs(node_id);

    auto [state, elements, constraints, solver] = model.CreateSystemWithSolver<>();
    constraints.UpdateDisplacement(bc_id, u_p);

    // Evaluate at the current state. q_delta is allocated uninitialized and is normally set by
    // PredictNextState; use non-zero values so any dependence on it (via the tangent operator)
    // would show up in the residual.
    auto parameters = StepParameters(true, 5, 0.01, 0.9);
    const auto q_delta = std::array{0.1, -0.2, 0.15, 0.12, -0.08, 0.05};
    auto host_q_delta = Kokkos::create_mirror_view(state.q_delta);
    for (auto component : std::views::iota(0U, 6U)) {
        host_q_delta(0, component) = q_delta[component];
    }
    Kokkos::deep_copy(state.q_delta, host_q_delta);

    step::ResetConstraints(constraints);
    step::AssembleSystem(parameters, solver, elements, state, constraints);
    const auto b = ToDenseVector(solver.b);

    ASSERT_EQ(solver.num_system_dofs, 3U);
    ASSERT_EQ(b.size(), 6);
    for (auto i : std::views::iota(0, 3)) {
        const auto component = static_cast<size_t>(i);
        EXPECT_NEAR(b(i), 0., 1.e-14) << "node row " << i;
        EXPECT_NEAR(b(3 + i), u[component] - u_p[component], 1.e-14) << "constraint row " << i;
    }
}

namespace {

// Single node held by a 3-DOF prescribed BC, set up at a base point for iteration-matrix checks:
// zeroed constraint work arrays, non-zero λ, q_prev from the model displacement, and non-zero
// q_delta (it should not affect a 3-DOF constraint). FiniteDifferenceIterationMatrix is centred on
// q_prev ⊕ h·q_delta, so q is then set to exactly that by a zero Newton update; the assembled and
// finite-difference matrices are then evaluated at the same point.
auto CreateIterationMatrixSystem(StepParameters& parameters) {
    const auto u = std::array{0.1, -0.2, 0.3, 1., 0., 0., 0.};
    const auto u_p = std::array{0.4, 0.5, -0.6, 0.8775825618903728, 0., 0.479425538604203, 0.};

    auto model = Model();
    model.SetGravity(0., 0., 0.);
    const auto node_id =
        model.AddNode().SetPosition(1., 2., 3., 1., 0., 0., 0.).SetDisplacement(u).Build();
    const auto bc_id = model.AddPrescribedBC3DOFs(node_id);

    auto system = model.CreateSystemWithSolver<>();
    auto& [state, elements, constraints, solver] = system;
    constraints.UpdateDisplacement(bc_id, u_p);

    step::ResetConstraints(constraints);
    const auto lambda = std::array{0.3, -0.1, 0.2};
    auto host_lambda = Kokkos::create_mirror_view(constraints.lambda);
    Kokkos::deep_copy(host_lambda, constraints.lambda);
    for (auto component : std::views::iota(0U, 3U)) {
        host_lambda(bc_id, component) = lambda[component];
    }
    Kokkos::deep_copy(constraints.lambda, host_lambda);

    Kokkos::deep_copy(state.q_prev, state.q);
    const auto q_delta = std::array{0.1, -0.2, 0.15, 0.12, -0.08, 0.05};
    auto host_q_delta = Kokkos::create_mirror_view(state.q_delta);
    for (auto component : std::views::iota(0U, 6U)) {
        host_q_delta(0, component) = q_delta[component];
    }
    Kokkos::deep_copy(state.q_delta, host_q_delta);

    // Zero Newton update: q = q_prev ⊕ h·q_delta
    Kokkos::deep_copy(solver.x, 0.);
    step::UpdateStatePrediction(parameters, solver, state);

    return system;
}

// Expected iteration matrix [0 Bᵀ; B 0] with B = I₃. Conditioning leaves it unchanged: the Bᵀ
// block is scaled by c (node rows) and 1/c (constraint columns).
Eigen::MatrixXd ExpectedIterationMatrix() {
    Eigen::MatrixXd expected = Eigen::MatrixXd::Zero(6, 6);
    expected.topRightCorner(3, 3) = Eigen::Matrix3d::Identity();
    expected.bottomLeftCorner(3, 3) = Eigen::Matrix3d::Identity();
    return expected;
}

// The Bᵀ block (node rows × constraint columns) must equal the transpose of the B block
// (constraint rows × node columns)
void ExpectBTransposeMatchesB(
    const Eigen::MatrixXd& matrix, size_t num_system_dofs, double tolerance, const std::string& label
) {
    const auto n = static_cast<Eigen::Index>(num_system_dofs);
    const auto m = matrix.rows() - n;
    const Eigen::MatrixXd B = matrix.bottomLeftCorner(m, n);
    const Eigen::MatrixXd BT = matrix.topRightCorner(n, m);
    EXPECT_LT((BT - B.transpose()).cwiseAbs().maxCoeff(), tolerance) << label << " B:\n"
                                                                     << B << "\nBᵀ block:\n"
                                                                     << BT;
}

}  // namespace

// The conditioned iteration matrix the linear solver sees (solver.A after AssembleSystem) matches
// a finite difference taken through the same conditioning and Newton update path as SolveStep.
TEST(CalculatePrescribedBC3DOFConstraintTests, ConditionedIterationMatrix) {
    auto parameters = StepParameters(true, 5, 0.01, 0.9);
    auto [state, elements, constraints, solver] = CreateIterationMatrixSystem(parameters);

    step::AssembleSystem(parameters, solver, elements, state, constraints);
    const auto assembled = ToDenseMatrix(solver.A);

    const auto finite_difference =
        FiniteDifferenceIterationMatrix(parameters, solver, elements, state, constraints, true);

    ASSERT_EQ(solver.num_system_dofs, 3U);
    ASSERT_EQ(finite_difference.rows(), 6);

    // Guard against a degenerate finite difference
    EXPECT_LT((finite_difference - ExpectedIterationMatrix()).cwiseAbs().maxCoeff(), 1.e-8)
        << finite_difference;

    EXPECT_LT((assembled - finite_difference).cwiseAbs().maxCoeff(), 1.e-8)
        << "AssembleSystem:\n"
        << assembled << "\nFinite difference:\n"
        << finite_difference;

    ExpectBTransposeMatchesB(assembled, solver.num_system_dofs, 1.e-14, "AssembleSystem");
    ExpectBTransposeMatchesB(finite_difference, solver.num_system_dofs, 1.e-8, "Finite difference");
}

// The constraint matrix from ExtractSystemMatrices (no tangent operator, no conditioning) matches
// an unconditioned finite difference. With no elements, the node block of the Jacobian is zero, so
// the Jacobian is the constraint matrix alone.
TEST(CalculatePrescribedBC3DOFConstraintTests, ExtractedIterationMatrix) {
    auto parameters = StepParameters(true, 5, 0.01, 0.9);
    auto [state, elements, constraints, solver] = CreateIterationMatrixSystem(parameters);

    const auto matrices =
        step::ExtractSystemMatrices(parameters, solver, elements, state, constraints);
    const auto extracted_constraint =
        ToDenseMatrix(matrices.row_map, matrices.col_indices, matrices.constraint_matrix_values);

    const auto finite_difference =
        FiniteDifferenceIterationMatrix(parameters, solver, elements, state, constraints, false);

    ASSERT_EQ(solver.num_system_dofs, 3U);
    ASSERT_EQ(finite_difference.rows(), 6);

    // Guard against a degenerate finite difference
    EXPECT_LT((finite_difference - ExpectedIterationMatrix()).cwiseAbs().maxCoeff(), 1.e-8)
        << finite_difference;

    EXPECT_LT((extracted_constraint - finite_difference).cwiseAbs().maxCoeff(), 1.e-8)
        << "ExtractSystemMatrices:\n"
        << extracted_constraint << "\nFinite difference:\n"
        << finite_difference;

    ExpectBTransposeMatchesB(
        extracted_constraint, solver.num_system_dofs, 1.e-14, "ExtractSystemMatrices"
    );
    ExpectBTransposeMatchesB(finite_difference, solver.num_system_dofs, 1.e-8, "Finite difference");
}

// Two 3-DOF nodes with prescribed displacement joined by a spring.
//  Spring force allows for analytical check of constraint reactions.
TEST(CalculatePrescribedBC3DOFConstraintTests, LagrangeMultipliersBalanceSpringForce) {
    constexpr auto k = 10.;
    constexpr auto l_ref = 0.5;
    const auto d = std::array{0.6, -0.8, 1.2};

    auto model = Model();
    model.SetGravity(0., 0., 0.);
    const auto node_a = model.AddNode().SetPosition(0., 0., 0., 1., 0., 0., 0.).Build();
    // Start B off node A: the spring force is singular at zero length (l_ref / l)
    const auto node_b = model.AddNode()
                            .SetPosition(0., 0., 0., 1., 0., 0., 0.)
                            .SetDisplacement(0.1, 0.2, -0.1, 1., 0., 0., 0.)
                            .Build();
    model.AddSpringElement(node_a, node_b, k, l_ref);
    const auto bc_a = model.AddPrescribedBC3DOFs(node_a);
    const auto bc_b = model.AddPrescribedBC3DOFs(node_b);

    auto [state, elements, constraints, solver] = model.CreateSystemWithSolver<>();
    // constraints.UpdateDisplacement(bc_a, std::array{0., 0., 0., 1., 0., 0., 0.}); //Default
    constraints.UpdateDisplacement(bc_b, std::array{d[0], d[1], d[2], 1., 0., 0., 0.});

    auto parameters = StepParameters(true, 10, 0.01, 0.9);
    ASSERT_TRUE(Step(parameters, solver, elements, state, constraints));

    auto host_q = Kokkos::create_mirror_view(state.q);
    Kokkos::deep_copy(host_q, state.q);
    auto host_lambda = Kokkos::create_mirror_view(constraints.lambda);
    Kokkos::deep_copy(host_lambda, constraints.lambda);

    const auto l = std::hypot(d[0], d[1], d[2]);
    // F = k (l - l_ref). with tension as positive. Divide by l to prep vector components.
    const auto c1 = k * (l - l_ref) / l;
    for (auto component : std::views::iota(0U, 3U)) {
        EXPECT_NEAR(host_q(node_a, component), 0., 1.e-12) << "u_A " << component;
        EXPECT_NEAR(host_q(node_b, component), d[component], 1.e-12) << "u_B " << component;

        // Spring force on A, same as constraint force since constraint force is as an internal
        // force.
        const auto f = c1 * d[component];
        EXPECT_NEAR(host_lambda(bc_a, component), f, 1.e-10) << "λ_A " << component;
        EXPECT_NEAR(host_lambda(bc_b, component), -f, 1.e-10) << "λ_B " << component;
    }
}

// A single 3-DOF node held at zero displacement by a prescribed BC, with an external load.
TEST(CalculatePrescribedBC3DOFConstraintTests, LagrangeMultipliersBalanceAppliedForce) {
    const auto force = std::array{3., -4., 5.};

    auto model = Model();
    model.SetGravity(0., 0., 0.);
    const auto node_id = model.AddNode().SetPosition(1., 2., 3., 1., 0., 0., 0.).Build();
    const auto bc_id = model.AddPrescribedBC3DOFs(node_id);

    auto [state, elements, constraints, solver] = model.CreateSystemWithSolver<>();
    // constraints.UpdateDisplacement(bc_id, std::array{0., 0., 0., 1., 0., 0., 0.});

    auto host_f = Kokkos::create_mirror_view(state.f);
    Kokkos::deep_copy(host_f, 0.);
    for (auto component : std::views::iota(0U, 3U)) {
        host_f(node_id, component) = force[component];
    }
    Kokkos::deep_copy(state.f, host_f);

    auto parameters = StepParameters(true, 10, 0.01, 0.9);
    ASSERT_TRUE(Step(parameters, solver, elements, state, constraints));

    auto host_q = Kokkos::create_mirror_view(state.q);
    Kokkos::deep_copy(host_q, state.q);
    auto host_lambda = Kokkos::create_mirror_view(constraints.lambda);
    Kokkos::deep_copy(host_lambda, constraints.lambda);

    for (auto component : std::views::iota(0U, 3U)) {
        EXPECT_NEAR(host_q(node_id, component), 0., 1.e-12) << "u " << component;
        EXPECT_NEAR(host_lambda(bc_id, component), force[component], 1.e-10) << "λ " << component;
    }
}

// The finite difference is centred on q_prev ⊕ h·q_delta, so it refuses a q that differs from it
TEST(CalculatePrescribedBC3DOFConstraintTests, FiniteDifferenceRequiresConsistentQ) {
    auto parameters = StepParameters(true, 5, 0.01, 0.9);
    auto [state, elements, constraints, solver] = CreateIterationMatrixSystem(parameters);

    Kokkos::deep_copy(Kokkos::subview(state.q, 0, 0), 1.);

    EXPECT_THROW(
        FiniteDifferenceIterationMatrix(parameters, solver, elements, state, constraints, false),
        std::invalid_argument
    );
}

}  // namespace kynema_fmb::tests
