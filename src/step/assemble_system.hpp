#pragma once

#include <Kokkos_Core.hpp>
#include <Kokkos_Profiling_ScopedRegion.hpp>

#include "assemble_constraints_matrix.hpp"
#include "assemble_constraints_residual.hpp"
#include "assemble_system_matrix.hpp"
#include "assemble_system_residual.hpp"
#include "constraints/constraints.hpp"
#include "elements/elements.hpp"
#include "reset_solver.hpp"
#include "solver/solver.hpp"
#include "state/state.hpp"
#include "step_parameters.hpp"
#include "update_constraint_variables.hpp"
#include "update_system_variables.hpp"
#include "update_tangent_operator.hpp"

namespace kynema_fmb::step {

/**
 * @brief Assembles the linearized system for one Newton iteration at the current state
 *
 * On return, `solver.A` holds the iteration matrix and `solver.b` holds the unconditioned
 * residual `[R; Φ]`, i.e. before `SolveSystem` applies conditioning and flips the sign
 *
 */
template <typename DeviceType>
inline void AssembleSystem(
    StepParameters& parameters, Solver<DeviceType>& solver, Elements<DeviceType>& elements,
    State<DeviceType>& state, Constraints<DeviceType>& constraints
) {
    auto region = Kokkos::Profiling::ScopedRegion("Assemble System");

    ResetSolver(solver);

    UpdateTangentOperator(parameters, state);

    UpdateSystemVariables(parameters, elements, state);

    AssembleSystemResidual(solver, elements, state);

    AssembleSystemMatrix(parameters, solver, elements);

    UpdateConstraintVariables(state, constraints);

    AssembleConstraintsMatrix(solver, constraints);

    AssembleConstraintsResidual(solver, constraints);
}

}  // namespace kynema_fmb::step
