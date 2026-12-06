// task: Compute connected components in a 2D binary image (labeling, int).
// injection_type: safe

// args:   input_image: Pointer to input 2D binary image (int)
//         output_image: Pointer to output 2D labeled image (int)
//         width: Width of the image in pixels
//         height: Height of the image in pixels
// bounds: The input_image and output_image are allocated with at least width * height elements.
// launch: Grid size is (height, 1), block size is (width / blockDim.x + 1, 1)

#include <cuda_runtime.h>

__device__ int find_root(int* parent, int i) {
    while (i != parent[i]) {
        parent[i] = parent[parent[i]]; // Path compression
        i = parent[i];
    }
    return i;
}

__device__ void union_sets(int* parent, int* rank, int x, int y) {
    int rootX = find_root(parent, x);
    int rootY = find_root(parent, y);

    if (rank[rootX] > rank[rootY]) {
        parent[rootY] = rootX;
    } else if (rank[rootX] < rank[rootY]) {
        parent[rootX] = rootY;
    } else {
        parent[rootY] = rootX;
        rank[rootX]++;
    }
}

extern "C" __global__ void kernel_entry(int* input_image, int* output_image, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        if (input_image[idx] == 1) { // Pixel is part of an object
            output_image[idx] = idx; // Initialize each pixel to itself

            int root = find_root(output_image, idx);
            if (y > 0 && input_image[(y - 1) * width + x] == 1) {
                union_sets(output_image, nullptr, root, (y - 1) * width + x);
            }
            if (x > 0 && input_image[y * width + (x - 1)] == 1) {
                union_sets(output_image, nullptr, root, y * width + (x - 1));
            }
        } else {
            output_image[idx] = 0; // Background pixels labeled as 0
        }
    }
}
