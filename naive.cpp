#include <iostream>
#include <iterator>
#include <print>

int main() {
    int matrix1[3][3] = {
        {1,2,3},
        {4,5,6},
        {7,8,9}
    };

    int matrix2[3][3] = {
        {1,2,3},
        {4,5,6},
        {7,8,9}
    };

    size_t m1_rows = std::size(matrix1);
    size_t m1_cols = std::size(matrix1[0]);
    size_t m2_rows = std::size(matrix2);
    size_t m2_cols = std::size(matrix2[0]);

    std::println("Matrix1 (rows, cols) ({}, {}) \nMatrix2 (rows, cols) ({}, {})", m1_rows, m1_cols, m2_rows, m2_cols);

    if (m1_cols != m2_rows) {
        std::println("can't multiply: inner dimensions don't match");
        return 1;
    }

    int result[3][3] = {};
    for (size_t i = 0; i < m1_rows; i++) {
        for (size_t j = 0; j < m2_cols; j++) {
            int sum = 0;
            for (size_t k = 0; k < m1_cols; k++) {
                sum += matrix1[i][k] * matrix2[k][j];
            }
            result[i][j] = sum;
        }
    }

    std::println("Result:");
    for (size_t i = 0; i < m1_rows; i++) {
        for (size_t j = 0; j < m2_cols; j++) {
            std::print("{:5}", result[i][j]);
        }
        std::println();
    }
}
