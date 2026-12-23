#pragma once

#include <cstddef>

#include <Eigen/Dense>
#include <Kokkos_Core.hpp>

#include "model/model.hpp"
#include "step/assemble_system.hpp"
#include "step/predict_next_state.hpp"
#include "step/reset_constraints.hpp"
#include "step/step_parameters.hpp"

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

}  // namespace kynema_fmb::tests
