// RUN: triton-shared-opt --split-input-file --verify-diagnostics %s

// Valid: the scalar ONEPT form accepts any static one-element tile shape.
func.func @scalar_one_element(%b1: !tile.buf<[1], f32, ub>,
                              %b2: !tile.buf<[1,1], f32, ub>,
                              %s: f32) {
  tile.vstore %b1, %s : !tile.buf<[1], f32, ub>, f32
  tile.vstore %b2, %s : !tile.buf<[1,1], f32, ub>, f32
  return
}

// -----

// A scalar store still requires a UB destination.
func.func @scalar_l1(%b: !tile.buf<[1], f32, l1>, %s: f32) {
  // expected-error@+1 {{'tile.vstore' op requires a UB buffer}}
  tile.vstore %b, %s : !tile.buf<[1], f32, l1>, f32
  return
}

// -----

// The scalar form requires exactly one element.
func.func @scalar_two_elements(%b: !tile.buf<[2], f32, ub>, %s: f32) {
  // expected-error@+1 {{'tile.vstore' op expects a one-element tile for a scalar store}}
  tile.vstore %b, %s : !tile.buf<[2], f32, ub>, f32
  return
}

// -----

func.func @scalar_bad_type(%b: !tile.buf<[1], f32, ub>, %s: i32) {
  // expected-error@+1 {{'tile.vstore' op expects a tensor matching the tile, or a scalar whose type matches a one-element tile}}
  tile.vstore %b, %s : !tile.buf<[1], f32, ub>, i32
  return
}

// -----

func.func @scalar_index(%b: !tile.buf<[1], f32, ub>, %s: f32, %i: tensor<1xi32>) {
  // expected-error@+1 {{'tile.vstore' op a scalar store has a single lane and takes no index}}
  tile.vstore %b, %s[%i] : !tile.buf<[1], f32, ub>, f32[tensor<1xi32>]
  return
}

// -----

func.func @scalar_mask(%b: !tile.buf<[1], f32, ub>, %s: f32, %m: tensor<1xi1>) {
  // expected-error@+1 {{'tile.vstore' op a scalar store has a single lane and takes no mask}}
  tile.vstore %b, %s mask %m : !tile.buf<[1], f32, ub>, f32 mask tensor<1xi1>
  return
}

// -----

func.func @gather_index_shape(%b: !tile.buf<[2,4], f32, ub>, %idx: tensor<8xi32>) -> tensor<2x4xf32> {
  // expected-error@+1 {{'tile.vload' op expects one gather index per lane with the tile's shape}}
  %0 = tile.vload %b[%idx] : !tile.buf<[2,4], f32, ub>, tensor<8xi32> -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----

func.func @scatter_index_shape(%b: !tile.buf<[2,4], f32, ub>, %v: tensor<2x4xf32>, %idx: tensor<8xi32>) {
  // expected-error@+1 {{'tile.vstore' op expects one scatter index per lane with the tile's shape}}
  tile.vstore %b, %v[%idx] : !tile.buf<[2,4], f32, ub>, tensor<2x4xf32>[tensor<8xi32>]
  return
}

// -----

func.func @mask_shape(%b: !tile.buf<[2,4], f32, ub>, %v: tensor<2x4xf32>, %m: tensor<8xi1>) {
  // expected-error@+1 {{'tile.vstore' op expects a mask with one i1 lane per value lane}}
  tile.vstore %b, %v mask %m : !tile.buf<[2,4], f32, ub>, tensor<2x4xf32> mask tensor<8xi1>
  return
}

// -----

func.func @gather_index_matches(%b: !tile.buf<[2,4], f32, ub>, %idx: tensor<2x4xi32>) -> tensor<2x4xf32> {
  %0 = tile.vload %b[%idx] : !tile.buf<[2,4], f32, ub>, tensor<2x4xi32> -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----

func.func @too_wide(%b: !tile.buf<[128], f32, ub>) -> tensor<128xf32> {
  // expected-error@+1 {{'tile.vload' op tile is 4096 bits, but one SIMD register holds 2048; write a loop over smaller subviews}}
  %0 = tile.vload %b : !tile.buf<[128], f32, ub> -> tensor<128xf32>
  return %0 : tensor<128xf32>
}

// -----

func.func @load_store_dist_load(%b: !tile.buf<[64], f32, ub>) -> tensor<64xf32> {
  // expected-error@+1 {{'tile.vload' op unknown dist hint 'NORM_B32' for tile.vload; it is a store distribution, not a load distribution}}
  %0 = tile.vload %b {dist = "NORM_B32"} : !tile.buf<[64], f32, ub> -> tensor<64xf32>
  return %0 : tensor<64xf32>
}

// -----

func.func @load_store_dist_store(%b: !tile.buf<[64], f32, ub>, %v: tensor<64xf32>) {
  // expected-error@+1 {{'tile.vstore' op unknown dist hint 'NORM' for tile.vstore; it is a load distribution, not a store distribution}}
  tile.vstore %b, %v {dist = "NORM"} : !tile.buf<[64], f32, ub>, tensor<64xf32>
  return
}

// -----

func.func @dist_typo(%b: !tile.buf<[64], f32, ub>) -> tensor<64xf32> {
  // expected-error@+1 {{'tile.vload' op unknown dist hint 'NOT_A_DIST' for tile.vload}}
  %0 = tile.vload %b {dist = "NOT_A_DIST"} : !tile.buf<[64], f32, ub> -> tensor<64xf32>
  return %0 : tensor<64xf32>
}

// -----

func.func @scatter_16bit_elements(%b: !tile.buf<[64], f16, ub>, %v: tensor<64xf16>, %idx: tensor<64xi32>) {
  // expected-error@+1 {{'tile.vstore' op scatter supports 32-bit element types only}}
  tile.vstore %b, %v[%idx] : !tile.buf<[64], f16, ub>, tensor<64xf16>[tensor<64xi32>]
  return
}

// -----

func.func @scatter_16bit_index(%b: !tile.buf<[64], f32, ub>, %v: tensor<64xf32>, %idx: tensor<64xi16>) {
  // expected-error@+1 {{'tile.vstore' op expects 32-bit scatter indices}}
  tile.vstore %b, %v[%idx] : !tile.buf<[64], f32, ub>, tensor<64xf32>[tensor<64xi16>]
  return
}

// -----

func.func @gather_16bit_index(%b: !tile.buf<[64], f16, ub>, %idx: tensor<64xi16>) -> tensor<64xf16> {
  %0 = tile.vload %b[%idx] : !tile.buf<[64], f16, ub>, tensor<64xi16> -> tensor<64xf16>
  return %0 : tensor<64xf16>
}

// -----

func.func @dintlv_hint(%b: !tile.buf<[64], f32, ub>) -> tensor<64xf32> {
  // expected-error@+1 {{'tile.vload' op dist hint 'DINTLV_B32' is a two-register deinterleaving load and is not supported by the single-result hint path}}
  %0 = tile.vload %b {dist = "DINTLV_B32"} : !tile.buf<[64], f32, ub> -> tensor<64xf32>
  return %0 : tensor<64xf32>
}

// -----

func.func @gather_i16_non16_element(%b: !tile.buf<[64], f32, ub>, %idx: tensor<64xi16>) -> tensor<64xf32> {
  // expected-error@+1 {{'tile.vload' op 32-bit gather results require i32 indices}}
  %0 = tile.vload %b[%idx] : !tile.buf<[64], f32, ub>, tensor<64xi16> -> tensor<64xf32>
  return %0 : tensor<64xf32>
}

// -----

func.func @gather_i32_on_16bit(%b: !tile.buf<[128], f16, ub>, %idx: tensor<128xi32>) -> tensor<128xf16> {
  // expected-error@+1 {{'tile.vload' op 16-bit gather results require i16 indices}}
  %0 = tile.vload %b[%idx] : !tile.buf<[128], f16, ub>, tensor<128xi32> -> tensor<128xf16>
  return %0 : tensor<128xf16>
}

// -----

func.func @gather_i8_tile(%b: !tile.buf<[256], i8, ub>, %idx: tensor<256xi32>) -> tensor<256xi8> {
  // expected-error@+1 {{'tile.vload' op gather supports 16- and 32-bit element types only}}
  %0 = tile.vload %b[%idx] : !tile.buf<[256], i8, ub>, tensor<256xi32> -> tensor<256xi8>
  return %0 : tensor<256xi8>
}

// -----

func.func @load_index_with_dist(%b: !tile.buf<[64], f32, ub>, %idx: tensor<64xi32>) -> tensor<64xf32> {
  // expected-error@+1 {{'tile.vload' op a dist hint cannot be combined with an indexed load}}
  %0 = tile.vload %b[%idx] {dist = "NORM"} : !tile.buf<[64], f32, ub>, tensor<64xi32> -> tensor<64xf32>
  return %0 : tensor<64xf32>
}

// -----

func.func @store_index_with_dist(%b: !tile.buf<[64], f32, ub>, %v: tensor<64xf32>, %idx: tensor<64xi32>) {
  // expected-error@+1 {{'tile.vstore' op a dist hint cannot be combined with an indexed store}}
  tile.vstore %b, %v[%idx] {dist = "NORM_B32"} : !tile.buf<[64], f32, ub>, tensor<64xf32>[tensor<64xi32>]
  return
}

// -----

func.func @zero_element_load(%b: !tile.buf<[0], f32, ub>) -> tensor<0xf32> {
  // expected-error@+1 {{'tile.vload' op requires a non-empty tile (positive dimensions)}}
  %0 = tile.vload %b : !tile.buf<[0], f32, ub> -> tensor<0xf32>
  return %0 : tensor<0xf32>
}
