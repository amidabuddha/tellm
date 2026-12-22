use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use serde_json::Value;

#[derive(Debug, Clone)]
pub struct RecordedRequest {
    pub method: String,
    pub path: String,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}

impl RecordedRequest {
    /// The body of a JSON request. It must say that it is JSON: servers may
    /// refuse a body without its content type (xAI answers 415).
    pub fn json_body(&self) -> Value {
        assert_eq!(self.header("content-type"), Some("application/json"));
        serde_json::from_slice(&self.body).expect("request body must be valid JSON")
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .get(&name.to_ascii_lowercase())
            .map(String::as_str)
    }
}

pub struct MockResponse {
    status: u16,
    content_type: String,
    body: Vec<u8>,
    include_content_length: bool,
    delayed_chunks: Vec<(Duration, Vec<u8>)>,
}

impl MockResponse {
    pub fn json(status: u16, value: Value) -> Self {
        Self::bytes(
            status,
            "application/json",
            serde_json::to_vec(&value).expect("mock JSON response must serialize"),
        )
    }

    pub fn bytes(status: u16, content_type: &str, body: impl Into<Vec<u8>>) -> Self {
        Self {
            status,
            content_type: content_type.to_string(),
            body: body.into(),
            include_content_length: true,
            delayed_chunks: Vec::new(),
        }
    }

    pub fn bytes_without_content_length(
        status: u16,
        content_type: &str,
        body: impl Into<Vec<u8>>,
    ) -> Self {
        Self {
            include_content_length: false,
            ..Self::bytes(status, content_type, body)
        }
    }

    /// Append more body bytes after a pause since the preceding write.
    pub fn then_bytes(mut self, delay: Duration, bytes: impl Into<Vec<u8>>) -> Self {
        self.delayed_chunks.push((delay, bytes.into()));
        self
    }
}

pub struct MockHttpServer {
    base_url: String,
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
    shutdown: Option<(Arc<AtomicBool>, SocketAddr)>,
}

impl Drop for MockHttpServer {
    fn drop(&mut self) {
        if let Some((stop, addr)) = &self.shutdown {
            stop.store(true, Ordering::Release);
            let _ = TcpStream::connect(addr);
        }
    }
}

impl MockHttpServer {
    pub fn start(responses: Vec<MockResponse>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("mock server must bind");
        let addr = listener.local_addr().expect("mock server must have addr");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let thread_requests = Arc::clone(&requests);

        thread::spawn(move || {
            let mut responses = responses.into_iter().peekable();
            while responses.peek().is_some() {
                let (mut stream, _) = listener.accept().expect("mock server accept failed");
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .expect("mock server read timeout failed");
                // A client may drop a request it no longer needs, such as a
                // typing indicator aborted mid-send. That connection gets no
                // response; the next one does.
                let Some(request) = read_request(&mut stream) else {
                    continue;
                };
                thread_requests
                    .lock()
                    .expect("mock request lock poisoned")
                    .push(request);
                let response = responses.next().expect("peeked response");
                write_response(&mut stream, response);
            }
        });

        Self {
            base_url: format!("http://{addr}"),
            requests,
            shutdown: None,
        }
    }

    /// Serves requests using `handler` until this server is dropped.
    pub fn start_with(
        mut handler: impl FnMut(&RecordedRequest) -> MockResponse + Send + 'static,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("mock server must bind");
        let addr = listener.local_addr().expect("mock server must have addr");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let thread_requests = Arc::clone(&requests);
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);

        thread::spawn(move || {
            while !thread_stop.load(Ordering::Acquire) {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                if thread_stop.load(Ordering::Acquire) {
                    break;
                }
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .expect("mock server read timeout failed");
                let Some(request) = read_request(&mut stream) else {
                    continue;
                };
                thread_requests
                    .lock()
                    .expect("mock request lock poisoned")
                    .push(request.clone());
                let response = handler(&request);
                write_response(&mut stream, response);
            }
        });

        Self {
            base_url: format!("http://{addr}"),
            requests,
            shutdown: Some((stop, addr)),
        }
    }

    pub fn start_stalled() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("mock server must bind");
        let addr = listener.local_addr().expect("mock server must have addr");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let thread_requests = Arc::clone(&requests);

        thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("mock server accept failed");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("mock server read timeout failed");
            if let Some(request) = read_request(&mut stream) {
                thread_requests
                    .lock()
                    .expect("mock request lock poisoned")
                    .push(request);
            }
            thread::sleep(Duration::from_secs(5));
        });

        Self {
            base_url: format!("http://{addr}"),
            requests,
            shutdown: None,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn requests(&self) -> Vec<RecordedRequest> {
        self.requests
            .lock()
            .expect("mock request lock poisoned")
            .clone()
    }
}

/// Reads one request, or `None` when the client closed the connection
/// before sending all of it.
fn read_request(stream: &mut TcpStream) -> Option<RecordedRequest> {
    let mut buffer = Vec::new();
    let mut chunk = [0; 1024];
    let mut header_end = None;

    while header_end.is_none() {
        let read = stream.read(&mut chunk).ok()?;
        if read == 0 {
            return None;
        }
        buffer.extend_from_slice(&chunk[..read]);
        header_end = find_header_end(&buffer);
    }

    let header_end = header_end.expect("headers must be complete");
    let header_text = String::from_utf8_lossy(&buffer[..header_end]);
    let mut lines = header_text.split("\r\n");
    let request_line = lines.next().expect("request line missing");
    let mut request_parts = request_line.split_whitespace();
    let method = request_parts
        .next()
        .expect("request method missing")
        .to_string();
    let path = request_parts
        .next()
        .expect("request path missing")
        .to_string();

    let mut headers = BTreeMap::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
    }

    let content_length = headers
        .get("content-length")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0);
    let body_start = header_end + 4;
    while buffer.len() < body_start + content_length {
        let read = stream.read(&mut chunk).ok()?;
        if read == 0 {
            return None;
        }
        buffer.extend_from_slice(&chunk[..read]);
    }

    Some(RecordedRequest {
        method,
        path,
        headers,
        body: buffer[body_start..body_start + content_length].to_vec(),
    })
}

fn write_response(stream: &mut TcpStream, response: MockResponse) {
    let reason = if response.status == 200 {
        "OK"
    } else {
        "ERROR"
    };
    let content_length = if response.include_content_length {
        let extra: usize = response.delayed_chunks.iter().map(|(_, b)| b.len()).sum();
        format!("Content-Length: {}\r\n", response.body.len() + extra)
    } else {
        String::new()
    };
    let headers = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\n{content_length}Connection: close\r\n\r\n",
        response.status, reason, response.content_type
    );
    // A client that has gone away meanwhile simply misses its response.
    if stream.write_all(headers.as_bytes()).is_err() || stream.write_all(&response.body).is_err() {
        return;
    }
    for (delay, bytes) in response.delayed_chunks {
        thread::sleep(delay);
        if stream.write_all(&bytes).is_err() {
            return;
        }
    }
}

fn find_header_end(buffer: &[u8]) -> Option<usize> {
    buffer.windows(4).position(|window| window == b"\r\n\r\n")
}

pub fn body_contains(body: &[u8], needle: &[u8]) -> bool {
    needle.is_empty() || body.windows(needle.len()).any(|window| window == needle)
}
