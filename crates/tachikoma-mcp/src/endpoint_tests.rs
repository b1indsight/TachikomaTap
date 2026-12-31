use super::{BindError, BoundEndpoint, Endpoint};
use std::{
    io::ErrorKind,
    net::{SocketAddr, TcpListener, TcpStream},
    time::Duration,
};

fn reserve(addr: SocketAddr) -> Result<BoundEndpoint, BindError> {
    Endpoint::new(addr, "/mcp".into()).unwrap().bind()
}

// Retry only a collision while selecting the initial test port. All later
// attempts use the exact same address to catch leaked reservations.
fn initial_reservation() -> (SocketAddr, BoundEndpoint) {
    for _ in 0..4 {
        let addr = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        match reserve(addr) {
            Ok(bound) => return (addr, bound),
            Err(err) if err.0.kind() == ErrorKind::AddrInUse => continue,
            Err(err) => panic!("{err}"),
        }
    }
    panic!("could not reserve an initial test port");
}

#[test]
fn startup_reserves_only_its_address_without_listening() {
    let (addr, first) = initial_reservation();
    assert!(TcpStream::connect_timeout(&addr, Duration::from_millis(300)).is_err());
    assert!(matches!(reserve(addr), Err(e) if e.0.kind() == ErrorKind::AddrInUse));
    let (_, _other_port) = initial_reservation();
    let _left = Endpoint::ephemeral().bind().unwrap();
    let _right = Endpoint::ephemeral().bind().unwrap();
    drop(first);
    drop(reserve(addr).unwrap());
}

#[cfg(target_os = "linux")]
#[test]
fn reuse_window_still_excludes_a_second_startup() {
    let (addr, first) = initial_reservation();
    // Freeze the exact state after the TIME_WAIT fallback bind or just
    // before listen. Linux lets another reusable TCP socket bind here.
    first.socket.set_reuseaddr(true).unwrap();
    let second = Endpoint::new(addr, "/other".into()).unwrap().bind();
    assert!(matches!(second, Err(e) if e.0.kind() == ErrorKind::AddrInUse));

    // Check the independent IPv6 key even on hosts with IPv6 disabled.
    let v6 = SocketAddr::from((std::net::Ipv6Addr::LOCALHOST, addr.port()));
    let _other_ip = super::startup_lock(v6).unwrap();
    drop(first);
    drop(reserve(addr).unwrap());
}
