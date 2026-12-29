//! Zero-codegen single-segment Cap'n Proto RPC wire encoder/decoder for
//! Cloudflare Tunnel `RegistrationServer` (`InterfaceID = 0xf71695ec7fe85497`).
//!
//! All struct layouts and XOR'd default-true bits match `cloudflared` 2026.11.2
//! (`zombiezen.com/go/capnproto2/std/capnp/rpc/rpc.capnp.go` and
//! `tunnelrpc/proto/tunnelrpc.capnp.go`).

use std::fmt;
use std::net::IpAddr;

/// `tunnelrpc.RegistrationServer` interface ID.
pub const REGISTRATION_SERVER_INTERFACE_ID: u64 = 0xf716_95ec_7fe8_5497;
pub const METHOD_REGISTER_CONNECTION: u16 = 0;
pub const METHOD_UNREGISTER_CONNECTION: u16 = 1;
pub const METHOD_UPDATE_LOCAL_CONFIGURATION: u16 = 2;

// `rpc.Message` union discriminants (`which @uint16(0)`).
const MSG_UNIMPLEMENTED: u16 = 0;
const MSG_ABORT: u16 = 1;
const MSG_CALL: u16 = 2;
const MSG_RETURN: u16 = 3;
const MSG_FINISH: u16 = 4;
const MSG_BOOTSTRAP: u16 = 8;

// `rpc.Return` union discriminants (`which @uint16(6)`).
const RETURN_RESULTS: u16 = 0;
const RETURN_EXCEPTION: u16 = 1;
const RETURN_CANCELED: u16 = 2;

// `rpc.MessageTarget` union discriminants (`which @uint16(4)`).
const TARGET_IMPORTED_CAP: u16 = 0;
const TARGET_PROMISED_ANSWER: u16 = 1;

// `rpc.CapDescriptor` union discriminants (`which @uint16(0)`).
const CAP_DESC_SENDER_HOSTED: u16 = 1;
const CAP_DESC_SENDER_PROMISE: u16 = 2;

// `ConnectionResponse.result` union discriminants (`which @uint16(0)`).
const CONN_RESP_ERROR: u16 = 0;
const CONN_RESP_DETAILS: u16 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallTarget {
    ImportedCap(u32),
    PromisedAnswer { question_id: u32 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisterConnectionRequest<'a> {
    pub question_id: u32,
    pub target: CallTarget,
    pub account_tag: &'a str,
    pub tunnel_secret: &'a [u8],
    pub tunnel_id: [u8; 16],
    pub conn_index: u8,
    pub client_id: [u8; 16],
    pub features: &'a [&'a str],
    pub version: &'a str,
    pub arch: &'a str,
    pub origin_local_ip: Option<IpAddr>,
    pub replace_existing: bool,
    pub compression_quality: u8,
    pub num_previous_attempts: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RpcException {
    pub reason: String,
    pub exc_type: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectionError {
    pub cause: String,
    pub retry_after_ns: i64,
    pub should_retry: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectionDetails {
    pub uuid: Vec<u8>,
    pub location_name: String,
    pub tunnel_is_remotely_managed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectionResponse {
    Error(ConnectionError),
    Details(ConnectionDetails),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CapDescriptor {
    SenderHosted(u32),
    SenderPromise(u32),
    Other(u16),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RpcReturnPayload {
    Results {
        raw_content_ptr: u64,
        /// Byte offset of `results` Payload struct within segment 0, if present.
        content_ptr_word: Option<usize>,
        cap_table: Vec<CapDescriptor>,
    },
    Exception(RpcException),
    Canceled,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RpcMessage {
    Return {
        answer_id: u32,
        release_param_caps: bool,
        payload: RpcReturnPayload,
    },
    Abort(RpcException),
    Unimplemented,
    Other(u16),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CapnpError {
    Truncated,
    MultiSegmentUnsupported(u32),
    InvalidPointer,
    InvalidUtf8,
    UnexpectedMessage(&'static str),
}

impl fmt::Display for CapnpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "truncated Cap'n Proto message"),
            Self::MultiSegmentUnsupported(n) => {
                write!(f, "multi-segment Cap'n Proto message unsupported (segments={n})")
            }
            Self::InvalidPointer => write!(f, "invalid Cap'n Proto pointer"),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 in Cap'n Proto Text"),
            Self::UnexpectedMessage(m) => write!(f, "unexpected Cap'n Proto message: {m}"),
        }
    }
}

impl std::error::Error for CapnpError {}

/// Single-segment little-endian Cap'n Proto arena builder.
struct SegmentBuilder {
    words: Vec<u64>,
}

impl SegmentBuilder {
    fn new() -> Self {
        Self {
            words: Vec::with_capacity(32),
        }
    }

    fn alloc_struct(&mut self, data_words: u16, ptr_count: u16) -> usize {
        let start = self.words.len();
        let total = (data_words as usize) + (ptr_count as usize);
        self.words.resize(start + total, 0);
        start
    }

    fn write_u8(&mut self, struct_word: usize, byte_offset: usize, v: u8) {
        let w = struct_word + (byte_offset / 8);
        let shift = (byte_offset % 8) * 8;
        self.words[w] = (self.words[w] & !(0xffu64 << shift)) | ((v as u64) << shift);
    }

    fn write_u16(&mut self, struct_word: usize, byte_offset: usize, v: u16) {
        let w = struct_word + (byte_offset / 8);
        let shift = (byte_offset % 8) * 8;
        self.words[w] = (self.words[w] & !(0xffffu64 << shift)) | ((v as u64) << shift);
    }

    fn write_u32(&mut self, struct_word: usize, byte_offset: usize, v: u32) {
        let w = struct_word + (byte_offset / 8);
        let shift = (byte_offset % 8) * 8;
        self.words[w] = (self.words[w] & !(0xffff_ffffu64 << shift)) | ((v as u64) << shift);
    }

    fn write_u64(&mut self, struct_word: usize, byte_offset: usize, v: u64) {
        let w = struct_word + (byte_offset / 8);
        self.words[w] = v;
    }

    fn write_bit(&mut self, struct_word: usize, bit_offset: usize, v: bool) {
        let byte_offset = bit_offset / 8;
        let bit_in_byte = bit_offset % 8;
        let w = struct_word + (byte_offset / 8);
        let shift = (byte_offset % 8) * 8 + bit_in_byte;
        if v {
            self.words[w] |= 1u64 << shift;
        } else {
            self.words[w] &= !(1u64 << shift);
        }
    }

    fn set_struct_ptr(
        &mut self,
        ptr_word: usize,
        target_word: usize,
        data_words: u16,
        ptr_count: u16,
    ) {
        let offset = (target_word as i64) - ((ptr_word + 1) as i64);
        let lo = ((offset as i32) << 2) as u32; // low 2 bits = 0 (struct)
        let hi = (data_words as u32) | ((ptr_count as u32) << 16);
        self.words[ptr_word] = (lo as u64) | ((hi as u64) << 32);
    }

    fn alloc_data(&mut self, ptr_word: usize, data: &[u8]) {
        if data.is_empty() {
            self.words[ptr_word] = 0;
            return;
        }
        let target_word = self.words.len();
        let num_words = (data.len() + 7) / 8;
        self.words.resize(target_word + num_words, 0);
        for (i, &b) in data.iter().enumerate() {
            self.write_u8(target_word, i, b);
        }
        self.set_list_ptr(ptr_word, target_word, 2 /* byte */, data.len() as u32);
    }

    fn alloc_text(&mut self, ptr_word: usize, text: &str) {
        if text.is_empty() {
            self.words[ptr_word] = 0;
            return;
        }
        let bytes = text.as_bytes();
        let total = bytes.len() + 1; // NUL terminator required by Cap'n Proto Text
        let target_word = self.words.len();
        let num_words = (total + 7) / 8;
        self.words.resize(target_word + num_words, 0);
        for (i, &b) in bytes.iter().enumerate() {
            self.write_u8(target_word, i, b);
        }
        // trailing NUL byte is already zeroed by resize.
        self.set_list_ptr(ptr_word, target_word, 2 /* byte */, total as u32);
    }

    fn alloc_text_list(&mut self, ptr_word: usize, items: &[&str]) {
        if items.is_empty() {
            self.words[ptr_word] = 0;
            return;
        }
        let list_word = self.words.len();
        self.words.resize(list_word + items.len(), 0);
        self.set_list_ptr(ptr_word, list_word, 6 /* pointer */, items.len() as u32);
        for (i, item) in items.iter().enumerate() {
            self.alloc_text(list_word + i, item);
        }
    }

    fn set_list_ptr(&mut self, ptr_word: usize, target_word: usize, elem_size: u32, count: u32) {
        let offset = (target_word as i64) - ((ptr_word + 1) as i64);
        let lo = (((offset as i32) << 2) as u32) | 1; // low 2 bits = 1 (list)
        let hi = (elem_size & 0x7) | (count << 3);
        self.words[ptr_word] = (lo as u64) | ((hi as u64) << 32);
    }

    fn encode_framed(&self) -> Vec<u8> {
        let seg_words = self.words.len() as u32;
        let mut out = Vec::with_capacity(8 + self.words.len() * 8);
        out.extend_from_slice(&0u32.to_le_bytes()); // segment_count - 1 = 0
        out.extend_from_slice(&seg_words.to_le_bytes());
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Encodes `rpc.Message.bootstrap { questionId }`.
pub fn encode_bootstrap(question_id: u32) -> Vec<u8> {
    let mut seg = SegmentBuilder::new();
    let root_ptr = seg.alloc_struct(0, 1); // root pointer word 0
    let msg = seg.alloc_struct(1, 1); // Message: (8B, 1 ptr)
    seg.set_struct_ptr(root_ptr, msg, 1, 1);
    seg.write_u16(msg, 0, MSG_BOOTSTRAP);
    let boot = seg.alloc_struct(1, 1); // Bootstrap: (8B, 1 ptr)
    seg.set_struct_ptr(msg + 1, boot, 1, 1);
    seg.write_u32(boot, 0, question_id);
    seg.encode_framed()
}

/// Encodes `rpc.Message.finish { questionId, releaseResultCaps }`.
///
/// Remember Cap'n Proto XORs default-`true` bits on the wire:
/// `release_result_caps = false` sets wire bit 32 to `1`.
pub fn encode_finish(question_id: u32, release_result_caps: bool) -> Vec<u8> {
    let mut seg = SegmentBuilder::new();
    let root_ptr = seg.alloc_struct(0, 1);
    let msg = seg.alloc_struct(1, 1);
    seg.set_struct_ptr(root_ptr, msg, 1, 1);
    seg.write_u16(msg, 0, MSG_FINISH);
    let fin = seg.alloc_struct(1, 0); // Finish: (8B, 0 ptrs)
    seg.set_struct_ptr(msg + 1, fin, 1, 0);
    seg.write_u32(fin, 0, question_id);
    // Default is true, so on-wire bit is `!release_result_caps`.
    seg.write_bit(fin, 32, !release_result_caps);
    seg.encode_framed()
}

/// Encodes `rpc.Message.call` for `RegistrationServer.registerConnection`.
pub fn encode_register_connection(req: &RegisterConnectionRequest<'_>) -> Vec<u8> {
    let mut seg = SegmentBuilder::new();
    let root_ptr = seg.alloc_struct(0, 1);
    let msg = seg.alloc_struct(1, 1);
    seg.set_struct_ptr(root_ptr, msg, 1, 1);
    seg.write_u16(msg, 0, MSG_CALL);

    // Call: (24B = 3 data words, 3 ptrs)
    let call = seg.alloc_struct(3, 3);
    seg.set_struct_ptr(msg + 1, call, 3, 3);
    seg.write_u32(call, 0, req.question_id);
    seg.write_u16(call, 4, METHOD_REGISTER_CONNECTION);
    seg.write_u16(call, 6, 0); // sendResultsTo = caller (0)
    seg.write_u64(call, 8, REGISTRATION_SERVER_INTERFACE_ID);
    // allowThirdPartyTailCall @bit(128) = false

    // target = ptr(0) at call + 3
    write_call_target(&mut seg, call + 3, &req.target);

    // params = ptr(1) at call + 4 -> Payload: (0B, 2 ptrs)
    let payload = seg.alloc_struct(0, 2);
    seg.set_struct_ptr(call + 4, payload, 0, 2);

    // registerConnection_Params: (8B = 1 data word, 3 ptrs)
    let params = seg.alloc_struct(1, 3);
    seg.set_struct_ptr(payload, params, 1, 3);
    seg.write_u8(params, 0, req.conn_index);

    // auth = ptr(0) -> TunnelAuth: (0B, 2 ptrs)
    let auth = seg.alloc_struct(0, 2);
    seg.set_struct_ptr(params + 1, auth, 0, 2);
    seg.alloc_text(auth, req.account_tag);
    seg.alloc_data(auth + 1, req.tunnel_secret);

    // tunnelId = ptr(1) -> Data(16B)
    seg.alloc_data(params + 2, &req.tunnel_id);

    // options = ptr(2) -> ConnectionOptions: (8B = 1 data word, 2 ptrs)
    let opts = seg.alloc_struct(1, 2);
    seg.set_struct_ptr(params + 3, opts, 1, 2);
    seg.write_bit(opts, 0, req.replace_existing);
    seg.write_u8(opts, 1, req.compression_quality);
    seg.write_u8(opts, 2, req.num_previous_attempts);

    // client = ptr(0) -> ClientInfo: (0B, 4 ptrs)
    let client = seg.alloc_struct(0, 4);
    seg.set_struct_ptr(opts + 1, client, 0, 4);
    seg.alloc_data(client, &req.client_id);
    seg.alloc_text_list(client + 1, req.features);
    seg.alloc_text(client + 2, req.version);
    seg.alloc_text(client + 3, req.arch);

    // originLocalIp = ptr(1) -> Data(4B or 16B) or null
    if let Some(ip) = req.origin_local_ip {
        match ip {
            IpAddr::V4(v4) => seg.alloc_data(opts + 2, &v4.octets()),
            IpAddr::V6(v6) => seg.alloc_data(opts + 2, &v6.octets()),
        }
    }

    seg.encode_framed()
}

/// Encodes `rpc.Message.call` for `RegistrationServer.unregisterConnection`.
pub fn encode_unregister_connection(question_id: u32, target: &CallTarget) -> Vec<u8> {
    let mut seg = SegmentBuilder::new();
    let root_ptr = seg.alloc_struct(0, 1);
    let msg = seg.alloc_struct(1, 1);
    seg.set_struct_ptr(root_ptr, msg, 1, 1);
    seg.write_u16(msg, 0, MSG_CALL);

    let call = seg.alloc_struct(3, 3);
    seg.set_struct_ptr(msg + 1, call, 3, 3);
    seg.write_u32(call, 0, question_id);
    seg.write_u16(call, 4, METHOD_UNREGISTER_CONNECTION);
    seg.write_u16(call, 6, 0); // sendResultsTo = caller
    seg.write_u64(call, 8, REGISTRATION_SERVER_INTERFACE_ID);

    write_call_target(&mut seg, call + 3, target);

    // Empty Payload (0B, 2 ptrs) with canonical empty unregisterConnection_Params (0B, 0 ptrs)
    let payload = seg.alloc_struct(0, 2);
    seg.set_struct_ptr(call + 4, payload, 0, 2);
    // Match capnproto2 canonical empty-struct pointer (offset = -1, data=0, ptrs=0).
    seg.words[payload] = 0xffff_fffc;
    seg.encode_framed()
}

fn write_call_target(seg: &mut SegmentBuilder, target_ptr_word: usize, target: &CallTarget) {
    // MessageTarget: (8B, 1 ptr)
    let mt = seg.alloc_struct(1, 1);
    seg.set_struct_ptr(target_ptr_word, mt, 1, 1);
    match target {
        CallTarget::ImportedCap(id) => {
            seg.write_u32(mt, 0, *id);
            seg.write_u16(mt, 4, TARGET_IMPORTED_CAP);
        }
        CallTarget::PromisedAnswer { question_id } => {
            seg.write_u16(mt, 4, TARGET_PROMISED_ANSWER);
            // PromisedAnswer: (8B, 1 ptr), transform left null (empty list)
            let pa = seg.alloc_struct(1, 1);
            seg.set_struct_ptr(mt + 1, pa, 1, 1);
            seg.write_u32(pa, 0, *question_id);
        }
    }
}

/// Decodes the length (in bytes) of the next framed Cap'n Proto message in `buf`,
/// returning `Ok(Some(total_frame_bytes))` when a full message is buffered.
pub fn peek_framed_message_len(buf: &[u8]) -> Result<Option<usize>, CapnpError> {
    if buf.len() < 8 {
        return Ok(None);
    }
    let seg_count_m1 = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    if seg_count_m1 != 0 {
        return Err(CapnpError::MultiSegmentUnsupported(seg_count_m1 + 1));
    }
    let seg_words = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
    let total = 8usize
        .checked_add(seg_words.checked_mul(8).ok_or(CapnpError::InvalidPointer)?)
        .ok_or(CapnpError::InvalidPointer)?;
    if buf.len() < total {
        Ok(None)
    } else {
        Ok(Some(total))
    }
}

/// Single-segment Cap'n Proto reader.
struct SegmentReader<'a> {
    bytes: &'a [u8],
}

#[derive(Clone, Copy)]
struct StructRef {
    data_start: usize, // word index
    data_words: usize,
    ptr_start: usize, // word index
    ptr_count: usize,
}

impl<'a> SegmentReader<'a> {
    fn from_framed(frame: &'a [u8]) -> Result<Self, CapnpError> {
        let len = peek_framed_message_len(frame)?.ok_or(CapnpError::Truncated)?;
        if len != frame.len() {
            // Allow slicing exact frame if caller passed exact buffer
            return Ok(Self {
                bytes: &frame[8..len],
            });
        }
        Ok(Self {
            bytes: &frame[8..len],
        })
    }

    fn word_count(&self) -> usize {
        self.bytes.len() / 8
    }

    fn read_word(&self, word_idx: usize) -> Result<u64, CapnpError> {
        let start = word_idx.checked_mul(8).ok_or(CapnpError::InvalidPointer)?;
        let end = start.checked_add(8).ok_or(CapnpError::InvalidPointer)?;
        let slice = self.bytes.get(start..end).ok_or(CapnpError::Truncated)?;
        Ok(u64::from_le_bytes(slice.try_into().unwrap()))
    }

    #[allow(dead_code)]
    fn read_u8(&self, st: StructRef, byte_offset: usize) -> u8 {
        if byte_offset >= st.data_words * 8 {
            return 0;
        }
        self.bytes[st.data_start * 8 + byte_offset]
    }

    fn read_u16(&self, st: StructRef, byte_offset: usize) -> u16 {
        if byte_offset + 2 > st.data_words * 8 {
            return 0;
        }
        let off = st.data_start * 8 + byte_offset;
        u16::from_le_bytes([self.bytes[off], self.bytes[off + 1]])
    }

    fn read_u32(&self, st: StructRef, byte_offset: usize) -> u32 {
        if byte_offset + 4 > st.data_words * 8 {
            return 0;
        }
        let off = st.data_start * 8 + byte_offset;
        u32::from_le_bytes(self.bytes[off..off + 4].try_into().unwrap())
    }

    fn read_i64(&self, st: StructRef, byte_offset: usize) -> i64 {
        if byte_offset + 8 > st.data_words * 8 {
            return 0;
        }
        let off = st.data_start * 8 + byte_offset;
        i64::from_le_bytes(self.bytes[off..off + 8].try_into().unwrap())
    }

    fn read_bit(&self, st: StructRef, bit_offset: usize) -> bool {
        let byte_offset = bit_offset / 8;
        let bit_in_byte = bit_offset % 8;
        if byte_offset >= st.data_words * 8 {
            return false;
        }
        (self.bytes[st.data_start * 8 + byte_offset] & (1 << bit_in_byte)) != 0
    }

    fn read_struct_ptr(&self, ptr_word: usize) -> Result<Option<StructRef>, CapnpError> {
        let raw = self.read_word(ptr_word)?;
        if raw == 0 {
            return Ok(None);
        }
        if (raw & 0x3) != 0 {
            return Err(CapnpError::InvalidPointer);
        }
        let lo = raw as u32;
        let hi = (raw >> 32) as u32;
        let offset = ((lo as i32) >> 2) as i64;
        let target = (ptr_word as i64) + 1 + offset;
        if target < 0 {
            return Err(CapnpError::InvalidPointer);
        }
        let data_start = target as usize;
        let data_words = (hi & 0xffff) as usize;
        let ptr_count = (hi >> 16) as usize;
        let end = data_start
            .checked_add(data_words)
            .and_then(|v| v.checked_add(ptr_count))
            .ok_or(CapnpError::InvalidPointer)?;
        if end > self.word_count() {
            return Err(CapnpError::Truncated);
        }
        Ok(Some(StructRef {
            data_start,
            data_words,
            ptr_start: data_start + data_words,
            ptr_count,
        }))
    }

    fn read_child_struct(&self, st: StructRef, idx: usize) -> Result<Option<StructRef>, CapnpError> {
        if idx >= st.ptr_count {
            return Ok(None);
        }
        self.read_struct_ptr(st.ptr_start + idx)
    }

    fn read_data(&self, st: StructRef, idx: usize) -> Result<Vec<u8>, CapnpError> {
        if idx >= st.ptr_count {
            return Ok(Vec::new());
        }
        let ptr_word = st.ptr_start + idx;
        let raw = self.read_word(ptr_word)?;
        if raw == 0 {
            return Ok(Vec::new());
        }
        if (raw & 0x3) != 1 {
            return Err(CapnpError::InvalidPointer);
        }
        let lo = raw as u32;
        let hi = (raw >> 32) as u32;
        let elem_size = hi & 0x7;
        let count = (hi >> 3) as usize;
        if elem_size != 2 {
            return Err(CapnpError::InvalidPointer);
        }
        let offset = ((lo as i32) >> 2) as i64;
        let target = (ptr_word as i64) + 1 + offset;
        if target < 0 {
            return Err(CapnpError::InvalidPointer);
        }
        let byte_start = (target as usize)
            .checked_mul(8)
            .ok_or(CapnpError::InvalidPointer)?;
        let byte_end = byte_start
            .checked_add(count)
            .ok_or(CapnpError::InvalidPointer)?;
        let slice = self.bytes.get(byte_start..byte_end).ok_or(CapnpError::Truncated)?;
        Ok(slice.to_vec())
    }

    fn read_text(&self, st: StructRef, idx: usize) -> Result<String, CapnpError> {
        let mut bytes = self.read_data(st, idx)?;
        if bytes.is_empty() {
            return Ok(String::new());
        }
        if bytes.last() == Some(&0) {
            bytes.pop();
        }
        String::from_utf8(bytes).map_err(|_| CapnpError::InvalidUtf8)
    }

    fn read_composite_list(&self, st: StructRef, idx: usize) -> Result<Vec<StructRef>, CapnpError> {
        if idx >= st.ptr_count {
            return Ok(Vec::new());
        }
        let ptr_word = st.ptr_start + idx;
        let raw = self.read_word(ptr_word)?;
        if raw == 0 {
            return Ok(Vec::new());
        }
        if (raw & 0x3) != 1 {
            return Err(CapnpError::InvalidPointer);
        }
        let lo = raw as u32;
        let hi = (raw >> 32) as u32;
        let elem_size = hi & 0x7;
        let total_words = (hi >> 3) as usize;
        if elem_size != 7 {
            return Err(CapnpError::InvalidPointer);
        }
        let offset = ((lo as i32) >> 2) as i64;
        let tag_word = (ptr_word as i64) + 1 + offset;
        if tag_word < 0 {
            return Err(CapnpError::InvalidPointer);
        }
        let tag_word = tag_word as usize;
        let tag = self.read_word(tag_word)?;
        if (tag & 0x3) != 0 {
            return Err(CapnpError::InvalidPointer);
        }
        let elem_count = ((tag as u32) >> 2) as usize;
        let tag_hi = (tag >> 32) as u32;
        let data_words = (tag_hi & 0xffff) as usize;
        let ptr_count = (tag_hi >> 16) as usize;
        let stride = data_words + ptr_count;
        if tag_word + 1 + total_words > self.word_count() || elem_count * stride > total_words {
            return Err(CapnpError::Truncated);
        }
        let mut out = Vec::with_capacity(elem_count);
        for i in 0..elem_count {
            let ds = tag_word + 1 + i * stride;
            out.push(StructRef {
                data_start: ds,
                data_words,
                ptr_start: ds + data_words,
                ptr_count,
            });
        }
        Ok(out)
    }

    fn parse_exception(&self, st: StructRef) -> Result<RpcException, CapnpError> {
        let reason = self.read_text(st, 0)?;
        let exc_type = self.read_u16(st, 4);
        Ok(RpcException { reason, exc_type })
    }
}

/// Decodes a framed single-segment Cap'n Proto RPC `Message`.
pub fn decode_rpc_message(frame: &[u8]) -> Result<RpcMessage, CapnpError> {
    let reader = SegmentReader::from_framed(frame)?;
    let msg = reader.read_struct_ptr(0)?.ok_or(CapnpError::InvalidPointer)?;
    let which = reader.read_u16(msg, 0);
    match which {
        MSG_RETURN => {
            let ret = reader
                .read_child_struct(msg, 0)?
                .ok_or(CapnpError::InvalidPointer)?;
            let answer_id = reader.read_u32(ret, 0);
            // Default true -> wire bit 32 XOR'd.
            let release_param_caps = !reader.read_bit(ret, 32);
            let ret_which = reader.read_u16(ret, 6);
            let payload = match ret_which {
                RETURN_RESULTS => {
                    let mut raw_content_ptr = 0u64;
                    let mut content_ptr_word = None;
                    let mut cap_table = Vec::new();
                    if let Some(p) = reader.read_child_struct(ret, 0)? {
                        if p.ptr_count >= 1 {
                            raw_content_ptr = reader.read_word(p.ptr_start)?;
                            if raw_content_ptr != 0 {
                                content_ptr_word = Some(p.ptr_start);
                            }
                        }
                        if p.ptr_count >= 2 {
                            for desc in reader.read_composite_list(p, 1)? {
                                let dwhich = reader.read_u16(desc, 0);
                                cap_table.push(match dwhich {
                                    CAP_DESC_SENDER_HOSTED => {
                                        CapDescriptor::SenderHosted(reader.read_u32(desc, 4))
                                    }
                                    CAP_DESC_SENDER_PROMISE => {
                                        CapDescriptor::SenderPromise(reader.read_u32(desc, 4))
                                    }
                                    other => CapDescriptor::Other(other),
                                });
                            }
                        }
                    }
                    RpcReturnPayload::Results {
                        raw_content_ptr,
                        content_ptr_word,
                        cap_table,
                    }
                }
                RETURN_EXCEPTION => {
                    let exc_st = reader
                        .read_child_struct(ret, 0)?
                        .ok_or(CapnpError::InvalidPointer)?;
                    RpcReturnPayload::Exception(reader.parse_exception(exc_st)?)
                }
                RETURN_CANCELED => RpcReturnPayload::Canceled,
                _ => return Err(CapnpError::UnexpectedMessage("unknown Return.which")),
            };
            Ok(RpcMessage::Return {
                answer_id,
                release_param_caps,
                payload,
            })
        }
        MSG_ABORT => {
            let exc_st = reader
                .read_child_struct(msg, 0)?
                .ok_or(CapnpError::InvalidPointer)?;
            Ok(RpcMessage::Abort(reader.parse_exception(exc_st)?))
        }
        MSG_UNIMPLEMENTED => Ok(RpcMessage::Unimplemented),
        other => Ok(RpcMessage::Other(other)),
    }
}

/// Extracts the bootstrap export ID from a `Return(answerId=0)` framed message.
pub fn decode_bootstrap_export_id(frame: &[u8]) -> Result<u32, CapnpError> {
    match decode_rpc_message(frame)? {
        RpcMessage::Return {
            payload:
                RpcReturnPayload::Results {
                    raw_content_ptr,
                    cap_table,
                    ..
                },
            ..
        } => {
            if (raw_content_ptr & 0x3) != 3 {
                return Err(CapnpError::UnexpectedMessage("bootstrap result is not a capability"));
            }
            let cap_idx = (raw_content_ptr >> 32) as usize;
            match cap_table.get(cap_idx) {
                Some(CapDescriptor::SenderHosted(id)) | Some(CapDescriptor::SenderPromise(id)) => {
                    Ok(*id)
                }
                _ => Err(CapnpError::UnexpectedMessage("missing senderHosted cap descriptor")),
            }
        }
        RpcMessage::Return {
            payload: RpcReturnPayload::Exception(_),
            ..
        } => Err(CapnpError::UnexpectedMessage("bootstrap returned exception")),
        _ => Err(CapnpError::UnexpectedMessage("expected bootstrap Return")),
    }
}

/// Decodes a `registerConnection` `Return` frame into `ConnectionResponse` (or `RpcException`).
pub fn decode_register_connection_return(
    frame: &[u8],
) -> Result<Result<ConnectionResponse, RpcException>, CapnpError> {
    let reader = SegmentReader::from_framed(frame)?;
    let msg = reader.read_struct_ptr(0)?.ok_or(CapnpError::InvalidPointer)?;
    if reader.read_u16(msg, 0) != MSG_RETURN {
        return Err(CapnpError::UnexpectedMessage("expected Return"));
    }
    let ret = reader
        .read_child_struct(msg, 0)?
        .ok_or(CapnpError::InvalidPointer)?;
    match reader.read_u16(ret, 6) {
        RETURN_EXCEPTION => {
            let exc_st = reader
                .read_child_struct(ret, 0)?
                .ok_or(CapnpError::InvalidPointer)?;
            Ok(Err(reader.parse_exception(exc_st)?))
        }
        RETURN_CANCELED => Ok(Err(RpcException {
            reason: "canceled".to_owned(),
            exc_type: 0,
        })),
        RETURN_RESULTS => {
            let payload = reader
                .read_child_struct(ret, 0)?
                .ok_or(CapnpError::InvalidPointer)?;
            let results = reader
                .read_child_struct(payload, 0)?
                .ok_or(CapnpError::InvalidPointer)?;
            let conn_resp = reader
                .read_child_struct(results, 0)?
                .ok_or(CapnpError::InvalidPointer)?;
            match reader.read_u16(conn_resp, 0) {
                CONN_RESP_ERROR => {
                    let err_st = reader
                        .read_child_struct(conn_resp, 0)?
                        .ok_or(CapnpError::InvalidPointer)?;
                    Ok(Ok(ConnectionResponse::Error(ConnectionError {
                        cause: reader.read_text(err_st, 0)?,
                        retry_after_ns: reader.read_i64(err_st, 0),
                        should_retry: reader.read_bit(err_st, 64),
                    })))
                }
                CONN_RESP_DETAILS => {
                    let det_st = reader
                        .read_child_struct(conn_resp, 0)?
                        .ok_or(CapnpError::InvalidPointer)?;
                    Ok(Ok(ConnectionResponse::Details(ConnectionDetails {
                        uuid: reader.read_data(det_st, 0)?,
                        location_name: reader.read_text(det_st, 1)?,
                        tunnel_is_remotely_managed: reader.read_bit(det_st, 0),
                    })))
                }
                _ => Err(CapnpError::UnexpectedMessage("unknown ConnectionResponse.which")),
            }
        }
        _ => Err(CapnpError::UnexpectedMessage("unknown Return.which")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv4Addr;

    #[test]
    fn finish_xors_default_true_bit_32() {
        let f_false = encode_finish(7, false);
        // Header (8) + root ptr (8) + Message (16) + Finish (8) = 40 bytes.
        assert_eq!(f_false.len(), 40);
        // Finish data starts at offset 8 + 8 + 16 = 32.
        assert_eq!(u32::from_le_bytes(f_false[32..36].try_into().unwrap()), 7);
        // Bit 32 = byte 4 bit 0 => 0x01 when releaseResultCaps == false.
        assert_eq!(f_false[36], 0x01);

        let f_true = encode_finish(7, true);
        assert_eq!(f_true[36], 0x00);
    }

    #[test]
    fn bootstrap_frame_layout() {
        let b = encode_bootstrap(0);
        // Header (8) + root ptr (8) + Message (16) + Bootstrap (16) = 48 bytes.
        assert_eq!(b.len(), 48);
        assert_eq!(u32::from_le_bytes(b[0..4].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()), 5);
        // Message.which = 8 (bootstrap)
        assert_eq!(u16::from_le_bytes(b[16..18].try_into().unwrap()), 8);
    }

    #[test]
    fn decodes_synthetic_bootstrap_and_connection_responses() {
        // Build Return(answerId=0) with capability ptr 0 and SenderHosted(42).
        let mut seg = SegmentBuilder::new();
        let root_ptr = seg.alloc_struct(0, 1);
        let msg = seg.alloc_struct(1, 1);
        seg.set_struct_ptr(root_ptr, msg, 1, 1);
        seg.write_u16(msg, 0, MSG_RETURN);
        let ret = seg.alloc_struct(2, 1);
        seg.set_struct_ptr(msg + 1, ret, 2, 1);
        seg.write_u32(ret, 0, 0);
        seg.write_u16(ret, 6, RETURN_RESULTS);
        let payload = seg.alloc_struct(0, 2);
        seg.set_struct_ptr(ret + 2, payload, 0, 2);
        // content = capability index 0
        seg.words[payload] = 3;
        // capTable = composite list of 1 CapDescriptor(1, 1)
        let tag_word = seg.words.len();
        seg.words.push(((1u32 << 2) as u64) | ((1u64 | (1u64 << 16)) << 32));
        let desc = seg.alloc_struct(1, 1);
        seg.set_list_ptr(payload + 1, tag_word, 7, 2);
        seg.write_u16(desc, 0, CAP_DESC_SENDER_HOSTED);
        seg.write_u32(desc, 4, 42);
        let frame = seg.encode_framed();
        assert_eq!(decode_bootstrap_export_id(&frame).unwrap(), 42);

        // Build Return(answerId=1) with ConnectionDetails.
        let mut seg = SegmentBuilder::new();
        let root_ptr = seg.alloc_struct(0, 1);
        let msg = seg.alloc_struct(1, 1);
        seg.set_struct_ptr(root_ptr, msg, 1, 1);
        seg.write_u16(msg, 0, MSG_RETURN);
        let ret = seg.alloc_struct(2, 1);
        seg.set_struct_ptr(msg + 1, ret, 2, 1);
        seg.write_u32(ret, 0, 1);
        seg.write_u16(ret, 6, RETURN_RESULTS);
        let payload = seg.alloc_struct(0, 2);
        seg.set_struct_ptr(ret + 2, payload, 0, 2);
        let results = seg.alloc_struct(0, 1);
        seg.set_struct_ptr(payload, results, 0, 1);
        let conn_resp = seg.alloc_struct(1, 1);
        seg.set_struct_ptr(results, conn_resp, 1, 1);
        seg.write_u16(conn_resp, 0, CONN_RESP_DETAILS);
        let det = seg.alloc_struct(1, 2);
        seg.set_struct_ptr(conn_resp + 1, det, 1, 2);
        seg.write_bit(det, 0, true);
        seg.alloc_data(det + 1, &[0xaa; 16]);
        seg.alloc_text(det + 2, "SJC");
        let frame = seg.encode_framed();
        assert_eq!(
            decode_register_connection_return(&frame).unwrap().unwrap(),
            ConnectionResponse::Details(ConnectionDetails {
                uuid: vec![0xaa; 16],
                location_name: "SJC".to_owned(),
                tunnel_is_remotely_managed: true,
            })
        );

        // Ensure registerConnection encoder produces framed single-segment output.
        let reg = encode_register_connection(&RegisterConnectionRequest {
            question_id: 1,
            target: CallTarget::PromisedAnswer { question_id: 0 },
            account_tag: "acct",
            tunnel_secret: &[1, 2, 3, 4],
            tunnel_id: [0x11; 16],
            conn_index: 2,
            client_id: [0x22; 16],
            features: &[],
            version: "2026.11.2",
            arch: "linux_arm64",
            origin_local_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 192))),
            replace_existing: false,
            compression_quality: 0,
            num_previous_attempts: 1,
        });
        assert_eq!(peek_framed_message_len(&reg).unwrap(), Some(reg.len()));
    }

    fn from_hex(s: &str) -> Vec<u8> {
        let mut out = Vec::with_capacity(s.len() / 2);
        let b = s.as_bytes();
        let mut i = 0;
        while i < b.len() {
            let hi = (b[i] as char).to_digit(16).unwrap() as u8;
            let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
            out.push((hi << 4) | lo);
            i += 2;
        }
        out
    }

    #[test]
    fn matches_go_capnproto2_wire_bytes_exact() {
        // Golden vectors emitted by zombiezen.com/go/capnproto2 v2.18.0 + cloudflared tunnelrpc/proto.
        assert_eq!(
            encode_bootstrap(0),
            from_hex("000000000500000000000000010001000800000000000000000000000100010000000000000000000000000000000000")
        );
        assert_eq!(
            encode_finish(7, false),
            from_hex("00000000040000000000000001000100040000000000000000000000010000000700000001000000")
        );
        assert_eq!(
            encode_finish(7, true),
            from_hex("00000000040000000000000001000100040000000000000000000000010000000700000000000000")
        );
        assert_eq!(
            encode_unregister_connection(2, &CallTarget::ImportedCap(42)),
            from_hex("000000000d00000000000000010001000200000000000000000000000300030002000000010000009754e87fec9516f7000000000000000008000000010001000c0000000000020000000000000000002a000000000000000000000000000000fcffffff000000000000000000000000")
        );
        assert_eq!(
            encode_register_connection(&RegisterConnectionRequest {
                question_id: 1,
                target: CallTarget::PromisedAnswer { question_id: 0 },
                account_tag: "acct",
                tunnel_secret: &[1, 2, 3, 4],
                tunnel_id: [0x11; 16],
                conn_index: 2,
                client_id: [0x22; 16],
                features: &[],
                version: "2026.11.2",
                arch: "linux_arm64",
                origin_local_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 192))),
                replace_existing: false,
                compression_quality: 0,
                num_previous_attempts: 1,
            }),
            from_hex("000000002700000000000000010001000200000000000000000000000300030001000000000000009754e87fec9516f700000000000000000800000001000100140000000000020000000000000000000000000001000000000000000100010000000000000000000000000000000000040000000100030000000000000000000200000000000000080000000000020015000000820000001800000001000200050000002a000000050000002200000061636374000000000102030400000000111111111111111111111111111111110000010000000000040000000000040029000000220000000d0000008200000000000000000000000d00000052000000110000006200000022222222222222222222222222222222323032362e31312e32000000000000006c696e75785f61726d36340000000000c0a801c000000000")
        );

        // Decode Go's Return messages byte-for-byte.
        let go_boot = from_hex("000000000b000000000000000100010003000000000000000000000002000100000000000000000000000000000000000000000000000200030000000000000001000000170000000400000001000100010000002a0000000000000000000000");
        assert_eq!(decode_bootstrap_export_id(&go_boot).unwrap(), 42);

        let go_det = from_hex("000000001100000000000000010001000300000000000000000000000200010001000000000000000000000000000000000000000000020004000000000001000000000000000000000000000100010001000000000000000000000001000200010000000000000005000000820000000900000022000000aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa534a430000000000");
        assert_eq!(
            decode_register_connection_return(&go_det).unwrap().unwrap(),
            ConnectionResponse::Details(ConnectionDetails {
                uuid: vec![0xaa; 16],
                location_name: "SJC".to_owned(),
                tunnel_is_remotely_managed: true,
            })
        );

        let go_err = from_hex("00000000100000000000000001000100030000000000000000000000020001000100000001000000000000000000000000000000000002000400000000000100000000000000000000000000010001000000000000000000000000000200010000f2052a010000000100000000000000010000004a00000045445550434f4e4e0000000000000000");
        match decode_rpc_message(&go_err).unwrap() {
            RpcMessage::Return { answer_id: 1, release_param_caps: false, .. } => {}
            other => panic!("unexpected rpc message: {other:?}"),
        }
        assert_eq!(
            decode_register_connection_return(&go_err).unwrap().unwrap(),
            ConnectionResponse::Error(ConnectionError {
                cause: "EDUPCONN".to_owned(),
                retry_after_ns: 5_000_000_000,
                should_retry: true,
            })
        );

        let go_exc = from_hex("000000000a0000000000000001000100030000000000000000000000020001000100000000000100000000000000000000000000010001000000000000000000010000006a000000756e617574686f72697a656400000000");
        assert_eq!(
            decode_register_connection_return(&go_exc).unwrap(),
            Err(RpcException {
                reason: "unauthorized".to_owned(),
                exc_type: 0,
            })
        );
    }
}
