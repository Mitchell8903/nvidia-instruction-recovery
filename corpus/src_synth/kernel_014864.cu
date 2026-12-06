// task: Update SU(3) gauge links using a heat bath algorithm (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x[] - gauge link matrix (4x4 complex double)
// bounds: x is 2D array with dimensions [gridDim.x * blockDim.x][4*4]
// launch: gridDim.x * blockDim.x should be a multiple of 32 for optimal performance
extern "C" __global__ void kernel_entry(double* x, const int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Extract the gauge link matrix elements
    double a11 = x[idx * 16]; // Out-of-bounds read here
    double a12 = x[idx * 16 + 1];
    double a13 = x[idx * 16 + 2];
    double a14 = x[idx * 16 + 3];
    double a21 = x[idx * 16 + 4];
    double a22 = x[idx * 16 + 5];
    double a23 = x[idx * 16 + 6];
    double a24 = x[idx * 16 + 7];
    double a31 = x[idx * 16 + 8];
    double a32 = x[idx * 16 + 9];
    double a33 = x[idx * 16 + 10];
    double a34 = x[idx * 16 + 11];
    double a41 = x[idx * 16 + 12];
    double a42 = x[idx * 16 + 13];
    double a43 = x[idx * 16 + 14];
    double a44 = x[idx * 16 + 15];

    // Compute the determinant of the gauge link matrix
    double det = a11 * (a22 * a33 * a44 - a23 * a32 * a44 - a24 * a33 * a42 + a24 * a32 * a43 +
                        a23 * a34 * a42 - a22 * a34 * a43) -
                a12 * (a21 * a33 * a44 - a23 * a31 * a44 - a24 * a33 * a41 + a24 * a31 * a43 +
                        a23 * a34 * a41 - a21 * a34 * a43) +
                a13 * (a21 * a32 * a44 - a22 * a31 * a44 - a24 * a32 * a41 + a24 * a31 * a42 +
                        a22 * a34 * a41 - a21 * a34 * a42) -
                a14 * (a21 * a32 * a43 - a22 * a31 * a43 - a23 * a32 * a41 + a23 * a31 * a42 +
                        a22 * a33 * a41 - a21 * a33 * a42);

    // Compute the inverse of the gauge link matrix
    double inv_det = 1.0 / det;
    double b11 = inv_det * (a22 * a33 * a44 - a23 * a32 * a44 - a24 * a33 * a42 + a24 * a32 * a43 +
                           a23 * a34 * a42 - a22 * a34 * a43);
    double b12 = inv_det * (-a12 * a33 * a44 + a13 * a32 * a44 + a14 * a33 * a42 - a14 * a32 * a43 -
                           a13 * a34 * a42 + a12 * a34 * a43);
    double b13 = inv_det * (a12 * a23 * a44 - a13 * a22 * a44 - a14 * a23 * a42 + a14 * a22 * a43 +
                           a13 * a24 * a42 - a12 * a24 * a43);
    double b14 = inv_det * (-a12 * a23 * a34 + a13 * a22 * a34 + a14 * a23 * a32 - a14 * a22 * a33 -
                           a13 * a24 * a32 + a12 * a24 * a33);
    double b21 = inv_det * (-a21 * a33 * a44 + a23 * a31 * a44 + a24 * a33 * a41 - a24 * a31 * a43 -
                           a23 * a34 * a41 + a21 * a34 * a42);
    double b22 = inv_det * (a11 * a33 * a44 - a13 * a31 * a44 - a14 * a33 * a41 + a14 * a31 * a43 +
                           a13 * a34 * a41 - a11 * a34 * a42);
    double b23 = inv_det * (-a11 * a23 * a44 + a13 * a21 * a44 + a14 * a23 * a41 - a14 * a21 * a43 -
                           a13 * a24 * a41 + a11 * a24 * a42);
    double b24 = inv_det * (a11 * a23 * a34 - a13 * a21 * a34 + a14 * a23 * a31 - a14 * a21 * a32 -
                           a13 * a24 * a31 + a11 * a24 * a32);
    double b31 = inv_det * (-a21 * a32 * a44 + a22 * a31 * a44 + a24 * a32 * a41 - a24 * a31 * a42 -
                           a22 * a34 * a41 + a21 * a34 * a43);
    double b32 = inv_det * (a11 * a32 * a44 - a12 * a31 * a44 - a14 * a32 * a41 + a14 * a31 * a42 +
                           a12 * a34 * a41 - a11 * a34 * a43);
    double b33 = inv_det * (-a11 * a22 * a44 + a12 * a21 * a44 + a14 * a22 * a41 - a14 * a21 * a42 -
                           a12 * a34 * a41 + a11 * a34 * a42);
    double b34 = inv_det * (a11 * a22 * a34 - a12 * a21 * a34 + a14 * a22 * a31 - a14 * a21 * a32 -
                           a12 * a34 * a31 + a11 * a34 * a32);
    double b41 = inv_det * (-a21 * a32 * a34 + a22 * a31 * a34 + a23 * a32 * a31 - a23 * a31 * a32 -
                           a22 * a34 * a31 + a21 * a34 * a32);
    double b42 = inv_det * (a11 * a32 * a34 - a12 * a31 * a34 - a13 * a32 * a31 + a13 * a31 * a32 +
                           a12 * a34 * a31 - a11 * a34 * a32);
    double b43 = inv_det * (-a11 * a22 * a34 + a12 * a21 * a34 + a13 * a22 * a31 - a13 * a21 * a32 -
                           a12 * a34 * a31 + a11 * a34 * a32);
    double b44 = inv_det * (a11 * a22 * a33 - a12 * a21 * a33 - a13 * a22 * a31 + a13 * a21 * a32 +
                           a12 * a23 * a31 - a11 * a23 * a32);

    // Update the gauge link matrix using the heat bath algorithm
    double alpha = 0.5; // Example value, should be tuned for optimal performance
    x[idx * 16] = a11 + alpha * (b11 - a11);
    x[idx * 16 + 1] = a12 + alpha * (b12 - a12);
    x[idx * 16 + 2] = a13 + alpha * (b13 - a13);
    x[idx * 16 + 3] = a14 + alpha * (b14 - a14);
    x[idx * 16 + 4] = a21 + alpha * (b21 - a21);
    x[idx * 16 + 5] = a22 + alpha * (b22 - a22);
    x[idx * 16 + 6] = a23 + alpha * (b23 - a23);
    x[idx * 16 + 7] = a24 + alpha * (b24 - a24);
    x[idx * 16 + 8] = a31 + alpha * (b31 - a31);
    x[idx * 16 + 9] = a32 + alpha * (b32 - a32);
    x[idx * 16 + 10] = a33 + alpha * (b33 - a33);
    x[idx * 16 + 11] = a34 + alpha * (b34 - a34);
    x[idx * 16 + 12] = a41 + alpha * (b41 - a41);
    x[idx * 16 + 13] = a42 + alpha * (b42 - a42);
    x[idx * 16 + 14] = a43 + alpha * (b43 - a43);
    x[idx * 16 + 15] = a44 + alpha * (b44 - a44);

    // Ensure bounds are not violated
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            if (x[idx * 16 + i * 4 + j] < -1.0e308 || x[idx * 16 + i * 4 + j] > 1.0e308) {
                x[idx * 16 + i * 4 + j] = 0.0; // Clamp out of bounds values
            }
        }
    }
}
