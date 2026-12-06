// task: Compute cell face coordinates from node coordinates (float3)
// injection_type: oob_read

// args:   node_coords: pointer to float3 array of node coordinates, 
//         face_coords: pointer to float3 array where the result will be stored,
//         num_nodes: number of nodes,
//         cell_faces: pointer to int4 array representing cell faces, format (node0, node1, node2, node3)
// bounds: node_coords and cell_faces are valid pointers, num_nodes is positive
// launch: gridDim.x * blockDim.x should be at least the number of cells

extern "C" __global__ void kernel_entry(float3* node_coords, float3* face_coords, int num_nodes, int4* cell_faces) {
    const int cell_id = blockIdx.x;
    const int node0 = cell_faces[cell_id].x;
    const int node1 = cell_faces[cell_id].y;
    const int node2 = cell_faces[cell_id].z;
    const int node3 = cell_faces[cell_id].w;

    if (node0 <= num_nodes && node1 <= num_nodes && node2 <= num_nodes && node3 <= num_nodes) {
        face_coords[4 * cell_id + 0] = node_coords[node0];
        face_coords[4 * cell_id + 1] = node_coords[node1 + 1]; // oob read
        face_coords[4 * cell_id + 2] = node_coords[node2];
        face_coords[4 * cell_id + 3] = node_coords[node3];
    }
}
