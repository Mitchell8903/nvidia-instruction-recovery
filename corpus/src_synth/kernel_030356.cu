// task: FEM element quality metric calculation (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *vertices, int *elements, float *quality, int num_elements
// bounds: vertices has at least 3*num_elements*2 elements, elements has at least num_elements*3 elements
// launch: grid-stride loop over elements

extern "C" __global__ void kernel_entry(float *vertices, int *elements, float *quality, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    const int v0 = elements[idx * 3];
    const int v1 = elements[idx * 3 + 1];
    const int v2 = elements[idx * 3 + 2];

    float x0 = vertices[v0 * 2];
    float y0 = vertices[v0 * 2 + 1];
    float x1 = vertices[v1 * 2];
    float y1 = vertices[v1 * 2 + 1];
    float x2 = vertices[v2 * 2];
    float y2 = vertices[v2 * 2 + 1];

    float a = x0 * (y1 - y2) + x1 * (y2 - y0) + x2 * (y0 - y1);
    float b = sqrt((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0));
    float c = sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
    float d = sqrt((x0 - x2) * (x0 - x2) + (y0 - y2) * (y0 - y2));

    if (a == 0.0f || b == 0.0f || c == 0.0f || d == 0.0f) {
        quality[idx] = -1.0f; // Invalid element
    } else {
        float s = a / (b + c);
        float t = a / (c + d);
        quality[idx] = 4 * a * a / (b * c + c * d + d * b) * s * t;
    }
}
