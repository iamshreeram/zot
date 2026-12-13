"""
app/kafka — Kafka integration for ZBot.

Feature-flagged via KAFKA_ENABLED in .env (default: false).
When disabled the bot falls back to direct in-process LLM calls — zero behaviour change.

Topics:
  zbot.bot.input    -> bot publishes mention/query events for backend processing
  zbot.bot.response -> backend publishes LLM replies back to the bot
"""
