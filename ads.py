"""Spot sponsor reads / ads in transcript text, so they are never picked as clips.

Phrases that almost only occur in ad reads (promo codes, "dot com slash", "% off",
betting disclaimers, "brought to you by"). Generic words such as "sponsor" or
"betting" on their own are left out: they also occur in normal conversation.
"""
import re

AD = re.compile(
    r"promo code|use (?:the )?code\b|discount code|coupon code|sponsored by|(?:our|today'?s|this week'?s) sponsors?\b|"
    r"brought to you by|dot com slash|\bcom slash|\.com/|link in the description|free trial|"
    r"(?:your )?first (?:order|month|box)\b|percent off|% off|\b(?:sign up|download) (?:at|now|today)\b|"
    r"place (?:a |your )?bets?\b|place to bet|sportsbook|gambling problem|1-800|terms (?:and|&) conditions|"
    r"(?:visit|go to|head to|head over to) [a-z]+\.(?:com|co|io|net)\b",
    re.I)


def is_ad(text):
    return bool(AD.search(text))
