#include <array>

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include "model/model.hpp"
#include "step/step_parameters.hpp"
#include "test_utilities/system_test_helpers.hpp"

namespace kynema_fmb::tests {

TEST(SystemTestHelpers, ToDenseMatrixAndVector) {
    // [[1, 0, 2], [0, 0, 0], [3, 4, 0]] with an empty middle row
    auto row_map = Kokkos::View<int[4], Kokkos::HostSpace>("row_map");
    auto cols = Kokkos::View<int[4], Kokkos::HostSpace>("cols");
    auto values = Kokkos::View<double[4], Kokkos::HostSpace>("values");
    const auto row_map_data = std::array{0, 2, 2, 4};
    const auto cols_data = std::array{0, 2, 0, 1};
    const auto values_data = std::array{1., 2., 3., 4.};
    for (auto i = 0U; i < 4U; ++i) {
        row_map(i) = row_map_data[i];
        cols(i) = cols_data[i];
        values(i) = values_data[i];
    }

    const auto dense = ToDenseMatrix(row_map, cols, values);
    auto expected = Eigen::MatrixXd(3, 3);
    expected << 1., 0., 2., 0., 0., 0., 3., 4., 0.;
    EXPECT_EQ(dense, expected);

    auto b = Kokkos::View<double* [1], Kokkos::LayoutLeft, Kokkos::HostSpace>("b", 3);
    b(0, 0) = 5.;
    b(1, 0) = 6.;
    b(2, 0) = 7.;
    EXPECT_EQ(ToDenseVector(b), Eigen::Vector3d(5., 6., 7.));
}

}  // namespace kynema_fmb::tests
