// task: Clip 2D polyline by rectangular extent (float, Cohen-Sutherland)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   polyline vertices (in, float2), polyline count (in, int), rect bounds (in, float4), output buffer (out, float2)
// bounds: grid size must be at least as large as the number of polygons. block size must be >= 1.
// launch: one thread per vertex

extern "C" __global__ void kernel_entry(float2* vertices, int vertexCount, float4 rectBounds, float2* output) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= vertexCount) { // Change to out-of-bounds write
        float2 vertex = vertices[index];
        float x = vertex.x;
        float y = vertex.y;

        int code = 0;
        if (x < rectBounds.x)     code |= 1; // left
        else if (x > rectBounds.z) code |= 2; // right
        if (y < rectBounds.w)     code |= 4; // bottom
        else if (y > rectBounds.y) code |= 8; // top

        if (code == 0) {
            output[index] = vertex;
        } else if (!(code & 1)) { // not left
            float t = (rectBounds.x - x) / (x - rectBounds.z);
            if (!(code & 2)) { // not right
                if (t < 1.0f && t >= 0.0f) {
                    output[index] = make_float2(rectBounds.x, y + t * (rectBounds.y - y));
                }
            } else if (!(code & 4)) { // not bottom
                if (t < 1.0f && t >= 0.0f) {
                    output[index] = make_float2(rectBounds.z, y + t * (rectBounds.w - y));
                }
            }
        } else if (!(code & 8)) { // not top
            float t = (rectBounds.y - y) / (y - rectBounds.w);
            if (!(code & 4)) { // not bottom
                if (t < 1.0f && t >= 0.0f) {
                    output[index] = make_float2(x + t * (rectBounds.z - x), rectBounds.y);
                }
            } else if (!(code & 2)) { // not right
                if (t < 1.0f && t >= 0.0f) {
                    output[index] = make_float2(x + t * (rectBounds.z - x), rectBounds.w);
                }
            }
        }
    }
}
