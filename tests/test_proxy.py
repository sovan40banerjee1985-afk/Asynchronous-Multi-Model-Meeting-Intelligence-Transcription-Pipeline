import pytest

from app.core.proxy import client_ip, is_trusted, limiter_key, parse_networks

CADDY = parse_networks("172.30.0.2")
LAN = parse_networks("10.0.0.0/8, 172.30.0.2/32")


def test_no_trusted_proxies_means_headers_are_never_believed():
    assert client_ip("203.0.113.9", "1.2.3.4", []) == "203.0.113.9"


def test_spoofed_header_from_untrusted_peer_is_ignored():
    # an attacker connects directly and claims to be 1.2.3.4
    assert client_ip("203.0.113.9", "1.2.3.4", CADDY) == "203.0.113.9"


def test_trusted_proxy_reports_the_real_client():
    assert client_ip("172.30.0.2", "198.51.100.7", CADDY) == "198.51.100.7"


def test_attacker_prepended_entries_are_ignored_rightmost_untrusted_wins():
    # client sent "X-Forwarded-For: 1.2.3.4"; the proxy appended the real address after it
    assert client_ip("172.30.0.2", "1.2.3.4, 198.51.100.7", CADDY) == "198.51.100.7"


def test_chain_through_two_trusted_proxies():
    assert client_ip("10.0.0.5", "198.51.100.7, 10.0.0.9", LAN) == "198.51.100.7"


def test_all_hops_trusted_falls_back_to_peer():
    assert client_ip("10.0.0.5", "10.0.0.9", LAN) == "10.0.0.5"


@pytest.mark.parametrize("junk", ["not-an-ip", "1.2.3.4, <script>", "", "   "])
def test_garbage_in_chain_falls_back_to_peer(junk):
    assert client_ip("172.30.0.2", junk, CADDY) == "172.30.0.2"


def test_non_ip_peer_is_returned_as_is_and_untrusted():
    assert client_ip("testclient", "1.2.3.4", CADDY) == "testclient"
    assert not is_trusted("testclient", CADDY) and not is_trusted(None, CADDY)


def test_parse_networks_validates_at_startup():
    assert parse_networks("") == [] and len(parse_networks(" 10.0.0.0/8 , ::1 ")) == 2
    with pytest.raises(ValueError):
        parse_networks("10.0.0.0/8, banana")


def test_ipv6_clients_share_a_slash64_bucket():
    assert limiter_key("2001:db8::1") == limiter_key("2001:db8::ffff") == "2001:db8::/64"
    assert limiter_key("2001:db8:0:1::1") != limiter_key("2001:db8::1")
    assert limiter_key("198.51.100.7") == "198.51.100.7" and limiter_key(None) == "unknown"
