// task: Compute Mean curvature (float) per vertex
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos:     Vertex positions (float)
//         norm:    Vertex normals (float)
//         curv:    Output mean curvature per vertex (float)
// bounds: grid size must be at least equal to the number of vertices
// launch: 1D grid, 1D block

__device__ float dot3(const float* a, const float* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

__device__ void cross3(const float* a, const float* b, float* c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

__device__ float length3(const float* v) {
    return sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

extern "C" __global__ void kernel_entry(float* pos, float* norm, float* curv, int numVertices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numVertices) return;

    // Compute Hessian matrix elements
    float hxx = 0.0f, hxy = 0.0f, hxz = 0.0f;
    float hyx = 0.0f, hyy = 0.0f, hyz = 0.0f;
    float hzx = 0.0f, hzy = 0.0f, hzz = 0.0f;

    for (int i = 0; i <= numVertices; ++i) { // Out-of-bounds read
        if (i == idx) continue;

        float dx = pos[3 * i] - pos[3 * idx];
        float dy = pos[3 * i + 1] - pos[3 * idx];
        float dz = pos[3 * i + 2] - pos[3 * idx];

        float d = length3(&norm[3 * i]);

        hxx += dx * dx / (d * d);
        hxy += dx * dy / (d * d);
        hxz += dx * dz / (d * d);
        hyx += dy * dx / (d * d);
        hyy += dy * dy / (d * d);
        hyz += dy * dz / (d * d);
        hzx += dz * dx / (d * d);
        hzy += dz * dy / (d * d);
        hzz += dz * dz / (d * d);
    }

    // Compute eigenvalues of Hessian
    float trace = hxx + hyy + hzz;
    float det = hxx * hyy * hzz + 2.0f * hxy * hyz * hzx - hxx * hyy * hzz - hxy * hxy * hzz - hyy * hyz * hyz - hzx * hzx * hyy;

    // Compute mean curvature
    float curv_value = trace / det;
    curv[idx] = curv_value;
}
