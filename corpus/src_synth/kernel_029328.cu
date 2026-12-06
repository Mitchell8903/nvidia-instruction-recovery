// task: Apply double-precision 4x4 matrix transform to double3 vertices
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   m - 4x4 double precision transformation matrix; v - array of double3 vertices; n - number of vertices
// bounds: None
// launch: N threads for N vertices, block size (1,1,1), grid size (N/1,1,1)
extern "C" __global__ void kernel_entry(double *m, double3 *v, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const double4 mat[4] = {
        {m[0], m[1], m[2], m[3]},
        {m[4], m[5], m[6], m[7]},
        {m[8], m[9], m[10], m[11]},
        {m[12], m[13], m[14], m[15]}
    };
    const double3 vertex = v[idx];

    double4 result = make_double4(
        mat[0].x * vertex.x + mat[1].x * vertex.y + mat[2].x * vertex.z + mat[3].x,
        mat[0].y * vertex.x + mat[1].y * vertex.y + mat[2].y * vertex.z + mat[3].y,
        mat[0].z * vertex.x + mat[1].z * vertex.y + mat[2].z * vertex.z + mat[3].z,
        1.0
    );

    v[idx] = make_double3(result.x, result.y, result.z);
}
