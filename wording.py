"""Sentence forms for reports, in three groups.

POOL is what a reader may be trained on. REARRANGED uses only words that occur
somewhere in POOL, in sentences that do not. UNSEEN turns on at least one word
that POOL never uses, so training on POOL cannot teach what it means.

In ordering forms {x} is the earlier event and {y} the later one. In
persistence forms {o} is the object, {r} the room and {t} the time.
"""

POOL = {
    "order": [
        "{x} came before {y}.",
        "{x} preceded {y}.",
        "{x} happened earlier than {y}.",
        "{x} occurred prior to {y}.",
        "{x} took place ahead of {y}.",
        "First came {x}, then {y}.",
        "{x} was followed by {y}.",
        "It was {x} that came before {y}.",
        "{x}, and only afterwards {y}.",
        "{x} had already happened when {y} began.",
        "We saw {x} first and {y} later.",
        "After {x} came {y}.",
        "Following {x} there was {y}.",
        "Later than {x} came {y}.",
        "{y} came after {x}.",
        "{y} followed {x}.",
        "{y} happened later than {x}.",
        "{y} occurred subsequent to {x}.",
        "{y} was preceded by {x}.",
        "It was {y} that came after {x}.",
        "{y} began only once {x} was over.",
        "Before {y} there was {x}.",
        "Prior to {y}, there was {x}.",
        "{y} waited until {x} had ended.",
        "Ahead of {y} came {x}.",
        "What preceded {y} was {x}.",
    ],
    "persist": [
        "The {o} was moved to the {r} at {t}.",
        "The {o} went into the {r} at {t}.",
        "The {o} was carried into the {r} at {t}.",
        "The {o} arrived in the {r} at {t}.",
        "The {o} was taken to the {r} at {t}.",
        "The {o} was placed in the {r} at {t}.",
        "The {o} reached the {r} at {t}.",
        "The {o} ended up in the {r} at {t}.",
        "At {t}, the {o} went into the {r}.",
        "At {t}, someone put the {o} in the {r}.",
        "At {t} the {o} was brought to the {r}.",
        "At {t}, somebody moved the {o} into the {r}.",
        "Someone carried the {o} to the {r} at {t}.",
        "Somebody left the {o} in the {r} at {t}.",
        "The {r} received the {o} at {t}.",
        "The {r} got the {o} at {t}.",
        "At {t}, the {r} took in the {o}.",
        "At {t}, into the {r} went the {o}.",
        "Into the {r} came the {o} at {t}.",
        "In the {r}, someone placed the {o} at {t}.",
        "To the {r} was brought the {o} at {t}.",
        "The {r} was where the {o} was taken at {t}.",
        "At {t}, the {r} was given the {o}.",
        "The {r} had the {o} delivered to it at {t}.",
        "It was the {r} that got the {o} at {t}.",
    ],
}

REARRANGED = {
    "order": [
        "{x} occurred earlier than {y}.",
        "{y} took place later than {x}.",
        "It was {x} that preceded {y}.",
        "After {x} there was {y}.",
        "Prior to {y} came {x}.",
        "What followed {x} was {y}.",
        "{y} happened only after {x}.",
        "Before {y} came {x}.",
    ],
    "persist": [
        "The {o} was brought into the {r} at {t}.",
        "At {t}, the {o} was carried to the {r}.",
        "At {t}, the {r} received the {o}.",
        "The {r} took in the {o} at {t}.",
        "Into the {r} went the {o} at {t}.",
        "Somebody placed the {o} in the {r} at {t}.",
        "At {t}, the {o} arrived in the {r}.",
        "It was the {r} that received the {o} at {t}.",
    ],
}

UNSEEN = {
    "order": [
        "{x} antedated {y}.",
        "{x} predates {y}.",
        "{y} postdates {x}.",
        "{y} trailed {x}.",
        "{x} was the forerunner of {y}.",
        "{y} ensued once {x} concluded.",
    ],
    "persist": [
        "The {r} now holds the {o}, as of {t}.",
        "The {r} accepted the {o} at {t}.",
        "At {t}, the {r} welcomed the {o}.",
        "The {o} migrated toward the {r} at {t}.",
        "The {o} was deposited inside the {r} at {t}.",
        "A porter lugged the {o} over to the {r} at {t}.",
    ],
}
