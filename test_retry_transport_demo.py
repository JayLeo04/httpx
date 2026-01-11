import time
import asyncio
import threading
import logging
import pytest
import httpx
from retry_transport import RetryTransport

# Setup logging
logging.basicConfig(level=logging.INFO)

def test_token_bucket_rate_limiting():
    """Test that token bucket limits rate correctly."""
    print("\n--- Testing Token Bucket Rate Limiting ---")
    transport = httpx.MockTransport(lambda req: httpx.Response(200))
    # Rate: 10/s, Cap: 5.
    retry_transport = RetryTransport(
        transport=transport,
        rate_limit_rate=10.0,
        rate_limit_capacity=5.0
    )
    
    client = httpx.Client(transport=retry_transport)
    
    start = time.monotonic()
    # First 5 should be instant (burst)
    # Next 5 should take ~0.5s total (0.1s each)
    # Total 10 requests.
    for i in range(10):
        client.get("http://test.com")
        
    duration = time.monotonic() - start
    print(f"Sent 10 requests in {duration:.4f}s (Expected > 0.4s)")
    assert duration >= 0.4, "Rate limit didn't slow down requests enough"
    assert duration < 1.5, "Rate limit slowed down too much"

def test_retry_on_status_error():
    """Test retry on 503."""
    print("\n--- Testing Retry on 503 ---")
    attempts = 0
    
    def handler(request):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503)
        return httpx.Response(200, text="success")

    transport = httpx.MockTransport(handler)
    retry_transport = RetryTransport(transport=transport, backoff_base=0.01) # fast retry
    client = httpx.Client(transport=retry_transport)
    
    response = client.get("http://test.com")
    assert response.status_code == 200
    assert response.text == "success"
    assert attempts == 3
    print("Successfully retried and got 200")

def test_max_retries_exceeded():
    """Test max retries limit."""
    print("\n--- Testing Max Retries Exceeded ---")
    attempts = 0
    
    def handler(request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(503)

    transport = httpx.MockTransport(handler)
    retry_transport = RetryTransport(transport=transport, max_retries=2, backoff_base=0.01)
    client = httpx.Client(transport=retry_transport)
    
    response = client.get("http://test.com")
    assert response.status_code == 503
    assert attempts == 3 # 1 initial + 2 retries
    print("Correctly stopped after max retries")

def test_non_idempotent_method():
    """Test POST is not retried by default."""
    print("\n--- Testing POST Method (No Retry) ---")
    attempts = 0
    
    def handler(request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(503)

    transport = httpx.MockTransport(handler)
    retry_transport = RetryTransport(transport=transport, backoff_base=0.01)
    client = httpx.Client(transport=retry_transport)
    
    response = client.post("http://test.com")
    assert response.status_code == 503
    assert attempts == 1
    print("POST request was not retried")

def test_extension_override():
    """Test per-request config override."""
    print("\n--- Testing Extension Override ---")
    attempts = 0
    
    def handler(request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(503)

    transport = httpx.MockTransport(handler)
    retry_transport = RetryTransport(transport=transport, backoff_base=0.01)
    client = httpx.Client(transport=retry_transport)
    
    # Force retry on POST
    response = client.post(
        "http://test.com", 
        extensions={"retry_config": {"retry_methods": ["POST"], "max_retries": 1}}
    )
    assert response.status_code == 503
    assert attempts == 2 # 1 initial + 1 retry
    print("Override successfully forced retry on POST")

@pytest.mark.asyncio
async def test_async_concurrency_and_rate_limit():
    """Test async high concurrency and rate limiting."""
    print("\n--- Testing Async Concurrency & Rate Limit ---")
    
    async def handler(request):
        return httpx.Response(200)

    transport = httpx.MockTransport(handler)
    # Rate: 100/s, Cap 10.
    retry_transport = RetryTransport(
        transport=transport, 
        rate_limit_rate=100.0, 
        rate_limit_capacity=10.0
    )
    
    async with httpx.AsyncClient(transport=retry_transport) as client:
        start = time.monotonic()
        tasks = [client.get("http://test.com") for _ in range(50)]
        await asyncio.gather(*tasks)
        duration = time.monotonic() - start
        
    # 50 reqs, 10 burst. 40 reqs need to wait.
    # Rate 100/s -> 0.01s per token.
    # Total time should be roughly 40 * 0.01 = 0.4s (plus overhead)
    # Actually, parallel requests will consume tokens.
    # The last request will wait roughly 0.4s.
    # Since they run concurrently, the total duration is determined by the last request.
    
    print(f"Async 50 requests took {duration:.4f}s")
    assert duration >= 0.35
    assert duration < 2.0

def test_sync_concurrency_thread_safety():
    """Test thread safety with multiple threads."""
    print("\n--- Testing Sync Thread Safety ---")
    
    def handler(request):
        time.sleep(0.01) # Simulate work
        return httpx.Response(200)

    transport = httpx.MockTransport(handler)
    retry_transport = RetryTransport(transport=transport, rate_limit_rate=50.0)
    client = httpx.Client(transport=retry_transport)
    
    def worker():
        for _ in range(10):
            client.get("http://test.com")

    threads = [threading.Thread(target=worker) for _ in range(5)]
    start = time.monotonic()
    for t in threads: t.start()
    for t in threads: t.join()
    duration = time.monotonic() - start
    
    # 5 threads * 10 reqs = 50 reqs.
    # Rate 50/s. Should take ~1s.
    print(f"Sync 50 requests (5 threads) took {duration:.4f}s")
    assert duration >= 0.8
    assert duration < 3.0

if __name__ == "__main__":
    # Run tests manually
    test_token_bucket_rate_limiting()
    test_retry_on_status_error()
    test_max_retries_exceeded()
    test_non_idempotent_method()
    test_extension_override()
    test_sync_concurrency_thread_safety()
    asyncio.run(test_async_concurrency_and_rate_limit())
    print("\nAll tests passed!")
