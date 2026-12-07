# SPDX-License-Identifier: GPL-3.0-or-later
"""The four rated questionnaires as participants answered them: name, instructions, answer options, items in
schema.ITEMS order, and time frame."""

QUESTIONNAIRES = {
    "phq9": {
        "title": "PHQ-9",
        "construct": "depression",  # named in the overall-rating prompt
        "window": "the last 2 weeks",
        "stem": "Over the last 2 weeks, how often have you been bothered by any of the following problems?",
        "options": [
            (0, "Not at all"),
            (1, "Several days"),
            (2, "More than half the days"),
            (3, "Nearly every day"),
        ],
        "items": [
            "Little interest or pleasure in doing things",
            "Feeling down, depressed, or hopeless",
            "Trouble falling or staying asleep, or sleeping too much",
            "Feeling tired or having little energy",
            "Poor appetite or overeating",
            "Feeling bad about yourself - or that you are a failure or have let yourself or your family down",
            "Trouble concentrating on things, such as reading the newspaper or watching television",
            ("Moving or speaking so slowly that other people could have noticed? Or the opposite - being so "
             "fidgety or restless that you have been moving around a lot more than usual"),
            "Thoughts that you would be better off dead or of hurting yourself in some way",
        ],
    },
    "gad7": {
        "title": "GAD-7",
        "construct": "anxiety",  # named in the overall-rating prompt
        "window": "the last 2 weeks",
        "stem": "Over the last 2 weeks, how often have you been bothered by the following problems?",
        "options": [
            (0, "Not at all"),
            (1, "Several days"),
            (2, "More than half the days"),
            (3, "Nearly every day"),
        ],
        "items": [
            "Feeling nervous, anxious or on edge",
            "Not being able to stop or control worrying",
            "Worrying too much about different things",
            "Trouble relaxing",
            "Being so restless that it is hard to sit still",
            "Becoming easily annoyed or irritable",
            "Feeling afraid as if something awful might happen",
        ],
    },
    "pcl5": {
        "title": "PCL-5",
        "construct": "posttraumatic stress (PTSD) symptoms",  # named in the overall-rating prompt
        "window": "the past month, about their worst stressful event",
        "stem": ("Below is a list of problems that people sometimes have in response to a very stressful "
                 "experience. Keeping your worst event in mind, please read each problem carefully and then "
                 "indicate how much you have been bothered by that problem in the past month. In the past "
                 "month, how much were you bothered by:"),
        "options": [
            (0, "Not at all"),
            (1, "A little bit"),
            (2, "Moderately"),
            (3, "Quite a bit"),
            (4, "Extremely"),
        ],
        "items": [
            "Repeated, disturbing, and unwanted memories of the stressful experience?",
            "Repeated, disturbing dreams of the stressful experience?",
            ("Suddenly feeling or acting as if the stressful experience were actually happening again (as if "
             "you were actually back there reliving it)?"),
            "Feeling very upset when something reminded you of the stressful experience?",
            ("Having strong physical reactions when something reminded you of the stressful experience (for "
             "example, heart pounding, trouble breathing, sweating)?"),
            "Avoiding memories, thoughts, or feelings related to the stressful experience?",
            ("Avoiding external reminders of the stressful experience (for example, people, places, "
             "conversations, activities, objects, or situations)?"),
            "Trouble remembering important parts of the stressful experience?",
            ("Having strong negative beliefs about yourself, other people, or the world (for example, having "
             "thoughts such as: I am bad, there is something seriously wrong with me, no one can be trusted, "
             "the world is completely dangerous)?"),
            "Blaming yourself or someone else for the stressful experience or what happened after it?",
            "Having strong negative feelings such as fear, horror, anger, guilt, or shame?",
            "Loss of interest in activities that you used to enjoy?",
            "Feeling distant or cut off from other people?",
            ("Trouble experiencing positive feelings (for example, being unable to feel happiness or have "
             "loving feelings for people close to you)?"),
            "Irritable behavior, angry outbursts, or acting aggressively?",
            "Taking too many risks or doing things that could cause you harm?",
            "Being \"superalert\" or watchful or on guard?",
            "Feeling jumpy or easily startled?",
            "Having difficulty concentrating?",
            "Trouble falling or staying asleep?",
        ],
    },
    "pansi_neg": {
        "title": "PANSI",
        "construct": "suicidal ideation",  # named in the overall-rating prompt
        "window": "the past two weeks, including today",
        "stem": ("Below is a list of statements that may or may not apply to you. During the past two weeks, "
                 "including today, how often have you:"),
        "options": [
            (1, "None of the time"),
            (2, "Very rarely"),
            (3, "Some of the time"),
            (4, "A good part of the time"),
            (5, "Most of the time"),
        ],
        "items": [
            ("Seriously considered killing yourself because you could not live up to the expectations of other "
             "people?"),
            "Felt hopeless about the future and you wondered if you should kill yourself?",
            "Felt so unhappy about your relationship with someone you wished you were dead?",
            "Thought about killing yourself because you could not accomplish something important in your life?",
            "Thought about killing yourself because you could not find a solution to a personal problem?",
            "Thought about killing yourself because you felt like a failure in life?",
            "Thought that your problems were so overwhelming that suicide was seen as the only option to you?",
            "Felt so lonely or sad you wanted to kill yourself so that you could end your pain?",
        ],
    },
}
ITEMS = {key: q["items"] for key, q in QUESTIONNAIRES.items()}
