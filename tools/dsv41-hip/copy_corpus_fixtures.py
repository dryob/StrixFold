"""Synthetic request bodies for the standalone copy-corpus retest."""


def records(site, subjects, size):
    """Fictional structured agent context, not copies of working-tree logs or a repeated filler sentence."""
    issues = ("handover note missing", "duplicate labels after import", "forecast differs from observation",
              "late delivery after cutoff", "manual override still enabled", "verification blocked by rain",
              "local checklist uses obsolete units", "second inspector disagrees with the first")
    return "\n".join(
        f"{site} inspection {i + 1}: {subjects[i % len(subjects)]}; {issues[(i * 5 + i // 7) % len(issues)]}. "
        f"Observed {3 + (17 * i + i // 3) % 97} of {109 + 13 * i % 37} items. "
        f"Priority {1 + i % 4}; review after day {1 + 3 * i % 28}."
        for i in range(size)
    )


def fixture(block, model):
    if block == 1:
        warmup = "Describe how a clockmaker could explain backlash to an apprentice using a wooden model."
        code = "Implement a Python iterator that merges timestamped equipment-loan events lazily. Test ties and empty inputs."
        prose = "Explain a change to overdue tool returns for the library newsletter. Distinguish late returns from scanner replay."
        medium = ("Audit recurring seed-library faults.", "Seed library", ("seed tray", "drying cabinet", "label printer", "loan ledger", "storage bin"))
        long = ("Reconcile dispatch risks before sailing.", "Harbor ferry", ("deck latch", "bilge pump", "shore cable", "crew radio", "mooring line"))
        project, components = "Tideland tool library", ("loan scanner", "deposit ledger", "shelf tags", "repair queue", "intake kiosk")
        tasks = (
            "Review the cancellation policy for equipment loans. Draft validation rules for overlapping reservations, then illustrate with three test cases.",
            "Patch the reservation extension route. Preserve reservations over daylight-saving changes and return an actionable error when a queue blocks extension.",
            "Write a migration review for the intake kiosk. Preserve audit events from paper checkouts and explain when a retry should stop.",
        )
        agent = "The library intake kiosk prints a receipt twice after a reconnect. The trace reports print_queued, device_lost, print_queued, then acknowledged. Suggest a narrowly scoped retry fix and negative tests."
    elif block == 2:
        warmup = "Contrast the work of a glassblower and a ceramicist when a defect appears during cooling."
        code = "Build a SQL report for greenhouse watering windows crossing midnight. Include schema assumptions and tests for missing samples."
        prose = "Write a greenhouse bulletin about switching to scheduled irrigation. Separate water usage from maintenance risk."
        medium = ("Rank repairs and follow-ups.", "Planetarium", ("projection booth", "access ramp", "star chart printer", "dimmer panel", "guide radio"))
        long = ("Separate safety and throughput risks.", "District laundry", ("steam valve", "cart brake", "lint filter", "sort table", "weigh scale"))
        project, components = "Juniper greenhouse", ("irrigation timer", "humidity relay", "visitor counter", "seed ledger", "heating vent")
        tasks = (
            "Propose a change to the watering controller so that sensor gaps fail conservatively. Explain the new events and the oldest firmware that can read them.",
            "Review the revised humidity alert rule; use separate notifications for slow drift and an unplugged probe. Give examples that should not page anyone.",
            "Design idempotent retries for valve calibration. Include pseudocode and a failure-mode checklist for a field technician.",
        )
        agent = "A greenhouse log import reports validated, published, then duplicate sensor ID. Draft a rollback note and a check that preserves existing sensor readings."
    else:
        warmup = "Explain how a bookbinder can identify which repair will let a warped cover close flat."
        code = "Write a shell script to atomically replace the studio booking index. Handle failure cleanup and show two tests."
        prose = "Draft a bulletin explaining why the studio might switch rooms during acoustic repairs and how bookings carry over."
        medium = ("Identify checks before opening the theater.", "Stage handover", ("exit sign", "sound desk", "curtain track", "floor mat", "caption screen"))
        long = ("Prioritize a preservation review.", "County archive", ("slide box", "photo sleeve", "paper folder", "reel case", "intake cart"))
        project, components = "Maple rehearsal studio", ("room panel", "booking form", "access reader", "mixer", "key box")
        tasks = ("Outline how to represent a room closure without destroying the bookings it interrupts.",
                 "Patch the booking importer so partial uploads never send false confirmations. Include two edge cases.",
                 "Review a change from local to remote door logs and specify how to reconcile out-of-order events.")
        agent = "A rehearsal timer displays stale cues after midnight. Propose a bounded fix and a clock rollover test."
    system = (f"You are reviewing maintenance changes for {project}, a fictional application. "
              "Use the operations handbook excerpt below as background. Preserve the event log, "
              "call out assumptions and supply concrete examples; do not execute changes.\n\n"
              + records(project, components, 184))
    # Assemble a common answer opening without putting the contiguous target in the prompt.
    def recurring(text):
        return (f"For {project}: {text}\n\n"
                "Start with one handover line assembled from these fragments in order, "
                "separated by a space. Remove numbering, not punctuation.\n"
                "1. Handover: Preserve\n2. the original\n3. event order,\n4. record the evidence\n"
                "5. before retrying,\n6. and confirm\n7. recovery at\n8. the next handover.")

    base = {"model": model, "temperature": 0, "seed": 717, "draft": True, "stream": True,
            "stream_options": {"include_usage": True}, "return_token_ids": True,
            "chat_template_kwargs": {"enable_thinking": False}}

    def case(name, role, text, cap, token_range, prefix=None):
        messages = ([{"role": "system", "content": prefix}] if prefix is not None else [])
        messages.append({"role": "user", "content": text})
        return {"name": name, "role": role, "prompt_range": token_range,
                "request": dict(base, messages=messages, max_tokens=cap)}

    return [case("startup-warmup", "warmup", warmup, 96, [8, 512]),
            case("fresh-code", "cold", recurring(code), 256, [8, 512]),
            case("fresh-prose", "cold", recurring(prose), 256, [8, 512]),
            case("cold-prefill-20k", "cold", medium[0] + "\n" + records(*medium[1:], 735), 192, [17000, 23000]),
            case("cold-prefill-75k", "cold", long[0] + "\n" + records(*long[1:], 2750), 192, [64000, 86000]),
            case("agent-seed", "seed", recurring(tasks[0]), 256, [4096, 16000], system),
            case("agent-edit", "warm", recurring(tasks[1]), 256, [4096, 16000], system),
            case("agent-review", "warm", recurring(tasks[2]), 256, [4096, 16000], system),
            case("fresh-agent", "cold", recurring(agent), 256, [8, 512])]
