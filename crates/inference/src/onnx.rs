//! Minimal ONNX (protobuf) exporter for [`TinyDetector`].
//!
//! The emitted graph is exactly the portable runtime's function:
//!
//! ```text
//! input[1,3,96,96]
//!   -> AveragePool(kernel=8,stride=8)      -> cellmap[1,3,12,12]
//!   -> Transpose(perm=[0,2,3,1])           -> nhwc[1,12,12,3]
//!   -> Reshape[1,144,3] -> MatMul(w_cls) -> Add(b_cls) -> Sigmoid -> heatmap[1,144,C]
//!   -> ReduceMean(axes=[1,2]) -> Reshape[1,3] -> MatMul(w_size) -> Add(b_size) -> Sigmoid -> size[1,2]
//! ```
//!
//! Protobuf field numbers follow the ONNX spec (ModelProto / GraphProto /
//! NodeProto / AttributeProto / TensorProto / ValueInfoProto).

use crate::{InferenceError, TinyDetector};

pub const ONNX_PRODUCER: &str = "VisionAgent";
pub const ONNX_IR_VERSION: i64 = 8;
pub const ONNX_OPSET: i64 = 13;

struct Pb(Vec<u8>);

fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

impl Pb {
    fn new() -> Self {
        Pb(Vec::new())
    }
    fn varint(&mut self, v: u64) {
        encode_varint(v, &mut self.0);
    }
    fn tag(&mut self, field: u32, wire: u32) {
        self.varint(((field as u64) << 3) | wire as u64);
    }
    fn int(&mut self, field: u32, v: i64) {
        self.tag(field, 0);
        self.varint(v as u64);
    }
    fn bytes(&mut self, field: u32, b: &[u8]) {
        self.tag(field, 2);
        self.varint(b.len() as u64);
        self.0.extend_from_slice(b);
    }
    fn string(&mut self, field: u32, s: &str) {
        self.bytes(field, s.as_bytes());
    }
    fn floats(&mut self, field: u32, vs: &[f32]) {
        let mut raw = Vec::with_capacity(vs.len() * 4);
        for v in vs {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.bytes(field, &raw);
    }
    fn ints(&mut self, field: u32, vs: &[i64]) {
        let mut raw = Vec::new();
        for v in vs {
            encode_varint(*v as u64, &mut raw);
        }
        self.bytes(field, &raw);
    }
    fn finish(self) -> Vec<u8> {
        self.0
    }
}

enum Data {
    Floats(Vec<f32>),
    Ints(Vec<i64>),
}

struct Tensor {
    name: &'static str,
    dims: Vec<i64>,
    data: Data,
}

impl Tensor {
    fn floats(name: &'static str, dims: Vec<i64>, data: Vec<f32>) -> Self {
        Tensor {
            name,
            dims,
            data: Data::Floats(data),
        }
    }
    fn ints(name: &'static str, dims: Vec<i64>, data: Vec<i64>) -> Self {
        Tensor {
            name,
            dims,
            data: Data::Ints(data),
        }
    }
    fn encode(&self) -> Vec<u8> {
        let mut p = Pb::new();
        p.ints(1, &self.dims);
        let ty = match self.data {
            Data::Floats(_) => 1, // FLOAT
            Data::Ints(_) => 7,   // INT64
        };
        p.int(2, ty);
        match &self.data {
            Data::Floats(f) => p.floats(4, f),
            Data::Ints(i) => p.ints(7, i),
        }
        p.string(8, self.name);
        p.finish()
    }
}

const ATTR_INTS: i64 = 7;

fn attr_int(name: &str, v: i64) -> Vec<u8> {
    let mut p = Pb::new();
    p.string(1, name);
    p.int(3, v);
    p.int(20, 2); // INT
    p.finish()
}

fn attr_ints(name: &str, vs: &[i64]) -> Vec<u8> {
    let mut p = Pb::new();
    p.string(1, name);
    p.ints(8, vs);
    p.int(20, ATTR_INTS);
    p.finish()
}

struct Node {
    name: String,
    op: &'static str,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attrs: Vec<Vec<u8>>,
}

impl Node {
    fn new(name: &str, op: &'static str, inputs: &[&str], outputs: &[&str]) -> Self {
        Node {
            name: name.to_string(),
            op,
            inputs: inputs.iter().map(|s| s.to_string()).collect(),
            outputs: outputs.iter().map(|s| s.to_string()).collect(),
            attrs: Vec::new(),
        }
    }
    fn with(mut self, attrs: Vec<Vec<u8>>) -> Self {
        self.attrs = attrs;
        self
    }
    fn encode(&self) -> Vec<u8> {
        let mut p = Pb::new();
        for i in &self.inputs {
            p.string(1, i);
        }
        for o in &self.outputs {
            p.string(2, o);
        }
        p.string(3, &self.name);
        p.string(4, self.op);
        for a in &self.attrs {
            p.bytes(5, a);
        }
        p.finish()
    }
}

fn value_info(name: &str, dims: &[i64]) -> Vec<u8> {
    let mut dim = Pb::new();
    for d in dims {
        let mut dd = Pb::new();
        dd.int(1, *d);
        dim.bytes(1, &dd.finish());
    }
    let mut tensor_type = Pb::new();
    tensor_type.int(1, 1); // FLOAT
    tensor_type.bytes(2, &dim.finish());
    let mut ty = Pb::new();
    ty.bytes(1, &tensor_type.finish());
    let mut p = Pb::new();
    p.string(1, name);
    p.bytes(2, &ty.finish());
    p.finish()
}

/// Build the ONNX ModelProto bytes for `detector`.
pub fn export_onnx(detector: &TinyDetector) -> Result<Vec<u8>, InferenceError> {
    if detector.classes.is_empty() || detector.w_cls.len() != detector.classes.len() * 3 {
        return Err(InferenceError::ModelInvalid(
            "cannot export: head shape mismatch".into(),
        ));
    }
    let grid = detector.grid as i64;
    let cells = grid * grid;
    let n_cls = detector.classes.len() as i64;
    let size = detector.input_size as i64;
    if size % grid != 0 {
        return Err(InferenceError::ModelInvalid(
            "cannot export: input_size not divisible by grid".into(),
        ));
    }
    let block = size / grid;

    let initializers = vec![
        Tensor::floats("w_cls", vec![3, n_cls], detector.w_cls.clone()),
        Tensor::floats("b_cls", vec![1, n_cls], detector.b_cls.clone()),
        Tensor::floats("w_size", vec![3, 2], detector.w_size.clone()),
        Tensor::floats("b_size", vec![1, 2], detector.b_size.clone()),
        Tensor::ints("flat_shape", vec![3], vec![1, cells, 3]),
        Tensor::ints("heat_shape", vec![3], vec![1, cells, n_cls]),
        Tensor::ints("g_shape", vec![2], vec![1, 3]),
    ];

    let nodes = vec![
        Node::new("pool", "AveragePool", &["input"], &["cellmap"]).with(vec![
            attr_ints("kernel_shape", &[block, block]),
            attr_ints("strides", &[block, block]),
            attr_int("count_include_pad", 1),
        ]),
        Node::new("to_nhwc", "Transpose", &["cellmap"], &["nhwc"])
            .with(vec![attr_ints("perm", &[0, 2, 3, 1])]),
        Node::new("flatten", "Reshape", &["nhwc", "flat_shape"], &["flat"]),
        Node::new("cls_matmul", "MatMul", &["flat", "w_cls"], &["cls_mm"]),
        Node::new("cls_bias", "Add", &["cls_mm", "b_cls"], &["cls_logits"]),
        Node::new("cls_act", "Sigmoid", &["cls_logits"], &["heat_flat"]),
        Node::new(
            "heat_out",
            "Reshape",
            &["heat_flat", "heat_shape"],
            &["heatmap"],
        ),
        Node::new("global_mean", "ReduceMean", &["nhwc"], &["g"])
            .with(vec![attr_ints("axes", &[1, 2]), attr_int("keepdims", 1)]),
        Node::new("g_flatten", "Reshape", &["g", "g_shape"], &["g2"]),
        Node::new("size_matmul", "MatMul", &["g2", "w_size"], &["size_mm"]),
        Node::new("size_bias", "Add", &["size_mm", "b_size"], &["size_logits"]),
        Node::new("size_act", "Sigmoid", &["size_logits"], &["size"]),
    ];

    let mut graph = Pb::new();
    for n in &nodes {
        graph.bytes(1, &n.encode());
    }
    graph.string(2, "visionagent_detect");
    for t in &initializers {
        graph.bytes(5, &t.encode());
    }
    graph.bytes(11, &value_info("input", &[1, 3, size, size]));
    graph.bytes(12, &value_info("heatmap", &[1, cells, n_cls]));
    graph.bytes(12, &value_info("size", &[1, 2]));

    let mut opset = Pb::new();
    opset.string(1, ""); // default ONNX domain
    opset.int(2, ONNX_OPSET);

    let mut model = Pb::new();
    model.int(1, ONNX_IR_VERSION);
    model.string(2, ONNX_PRODUCER);
    model.string(3, env!("CARGO_PKG_VERSION"));
    model.string(4, "ai.visionagent");
    model.int(5, detector.version as i64);
    model.bytes(7, &graph.finish());
    model.bytes(8, &opset.finish());
    Ok(model.finish())
}

/// Write `model.onnx` next to the JSON weights.
pub fn write_onnx(
    detector: &TinyDetector,
    path: &std::path::Path,
) -> Result<usize, InferenceError> {
    let bytes = export_onnx(detector)?;
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(path, &bytes)?;
    Ok(bytes.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contains(hay: &[u8], needle: &[u8]) -> bool {
        hay.windows(needle.len()).any(|w| w == needle)
    }

    #[test]
    fn exports_graph_with_expected_ops_and_opset() {
        let d = TinyDetector::new(vec!["red".into(), "green".into(), "blue".into()], 12, 96, 5)
            .unwrap();
        let bytes = export_onnx(&d).unwrap();
        assert!(bytes.len() > 800, "len={}", bytes.len());
        for op in [
            b"AveragePool".as_slice(),
            b"Transpose".as_slice(),
            b"Reshape".as_slice(),
            b"MatMul".as_slice(),
            b"Add".as_slice(),
            b"Sigmoid".as_slice(),
            b"ReduceMean".as_slice(),
        ] {
            assert!(
                contains(&bytes, op),
                "missing op {}",
                String::from_utf8_lossy(op)
            );
        }
        assert!(contains(&bytes, ONNX_PRODUCER.as_bytes()));
        assert!(contains(&bytes, b"visionagent_detect"));
        // initializers present
        for t in ["w_cls", "b_cls", "w_size", "b_size", "flat_shape"] {
            assert!(contains(&bytes, t.as_bytes()), "missing initializer {t}");
        }
    }

    #[test]
    fn rejects_inconsistent_head() {
        let mut d = TinyDetector::new(vec!["a".into()], 12, 96, 1).unwrap();
        d.w_cls.push(0.0);
        assert!(export_onnx(&d).is_err());
    }
}
