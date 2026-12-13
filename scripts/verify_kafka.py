"""
Quick Kafka connectivity + round-trip test for ZBot.
Usage: .venv/bin/python scripts/verify_kafka.py
"""
import asyncio
import uuid

from aiokafka import AIOKafkaConsumer, AIOKafkaProducer

BROKERS       = "localhost:9092"
TOPIC_INPUT   = "zbot.requests"
TOPIC_RESPONSE = "zbot.responses"


async def verify():
    print("=" * 60)
    print("ZBot Kafka Round-Trip Verification")
    print("=" * 60)

    # ── Step 1: Connect producer ──────────────────────────────────
    print("\n[1] Connecting producer...")
    producer = AIOKafkaProducer(bootstrap_servers=BROKERS)
    try:
        await producer.start()
    except Exception as e:
        print(f"  FAIL: Cannot connect to Kafka at {BROKERS}: {e}")
        print("  -> Start Kafka: podman compose up -d zookeeper kafka")
        return
    print(f"  OK: Producer connected to {BROKERS}")

    # ── Step 2: Publish to zbot.bot.input ─────────────────────────
    print(f"\n[2] Publishing test message to {TOPIC_INPUT}...")
    correlation_id = str(uuid.uuid4())
    payload = (
        f'{{"correlation_id":"{correlation_id}",'
        f'"meeting_id":0,"speaker":"TestUser","text":"hello nova",'
        f'"intent":"chat","instruction":"Respond to: hello nova",'
        f'"system_prompt":"You are ZBot.","bot_name":"nova"}}'
    )
    await producer.send_and_wait(TOPIC_INPUT, payload.encode())
    print(f"  OK: Published to {TOPIC_INPUT}")
    print(f"  correlation_id: {correlation_id}")

    # ── Step 3: Consume back from zbot.bot.input ──────────────────
    print(f"\n[3] Reading back from {TOPIC_INPUT}...")
    consumer_in = AIOKafkaConsumer(
        TOPIC_INPUT,
        bootstrap_servers=BROKERS,
        group_id=f"verify-in-{uuid.uuid4()}",
        auto_offset_reset="earliest",
        consumer_timeout_ms=5000,
    )
    await consumer_in.start()
    found = False
    try:
        async for msg in consumer_in:
            decoded = msg.value.decode()
            if correlation_id in decoded:
                print(f"  OK: Message received on {TOPIC_INPUT}:")
                print(f"  {decoded[:120]}")
                found = True
                break
    finally:
        await consumer_in.stop()

    if not found:
        print(f"  FAIL: Message not found on {TOPIC_INPUT}")

    # ── Step 4: Publish a mock response to zbot.bot.response ──────
    print(f"\n[4] Publishing mock response to {TOPIC_RESPONSE}...")
    response_payload = (
        f'{{"meeting_id":0,"correlation_id":"{correlation_id}",'
        f'"reply_text":"Hey, great to hear from you!"}}'
    )
    await producer.send_and_wait(TOPIC_RESPONSE, response_payload.encode())
    print(f"  OK: Published to {TOPIC_RESPONSE}")

    # ── Step 5: Consume back from zbot.bot.response ───────────────
    print(f"\n[5] Reading back from {TOPIC_RESPONSE}...")
    consumer_out = AIOKafkaConsumer(
        TOPIC_RESPONSE,
        bootstrap_servers=BROKERS,
        group_id=f"verify-out-{uuid.uuid4()}",
        auto_offset_reset="earliest",
        consumer_timeout_ms=5000,
    )
    await consumer_out.start()
    found_resp = False
    try:
        async for msg in consumer_out:
            decoded = msg.value.decode()
            if correlation_id in decoded:
                print(f"  OK: Response received on {TOPIC_RESPONSE}:")
                print(f"  {decoded[:120]}")
                found_resp = True
                break
    finally:
        await consumer_out.stop()

    await producer.stop()

    if not found_resp:
        print(f"  FAIL: Response not found on {TOPIC_RESPONSE}")

    print()
    if found and found_resp:
        print("=" * 60)
        print("PASS: Kafka round-trip working correctly!")
        print("=" * 60)
    else:
        print("FAIL: Some steps did not complete. Check broker status.")


if __name__ == "__main__":
    asyncio.run(verify())
