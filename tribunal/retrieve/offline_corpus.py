"""A tiny built-in corpus so the offline search provider returns coherent, varied
evidence for the demo question without any network. It deliberately mixes supportive
sources, sources full of caveats, one with a contradicting finding, and a tangential
source — so a live *offline* run still exercises supported / contradicted / unverifiable
paths and the UI's flags. With a real search key this module is never used.

Default demo question: "Does intermittent fasting improve metabolic health?"
"""

from __future__ import annotations

OFFLINE_DOCUMENTS: list[dict] = [
    {
        "title": "Randomized trial: time-restricted eating and insulin sensitivity",
        "url": "https://example.org/trt-insulin-rct",
        "content": (
            "In a randomized controlled trial, time-restricted eating improved insulin "
            "sensitivity in adults with prediabetes. Participants who ate within an "
            "eight-hour window showed lower fasting insulin and improved glucose control "
            "compared with the control group. The authors concluded that intermittent "
            "fasting can improve several markers of metabolic health over twelve weeks."
        ),
    },
    {
        "title": "Time-restricted eating and blood pressure",
        "url": "https://example.org/tre-blood-pressure",
        "content": (
            "Early time-restricted eating reduced blood pressure and markers of oxidative "
            "stress in a small crossover study. Mean systolic blood pressure fell even "
            "without weight loss, suggesting effects on metabolic health that are partly "
            "independent of calorie reduction."
        ),
    },
    {
        "title": "Meta-analysis: intermittent fasting versus continuous calorie restriction",
        "url": "https://example.org/if-vs-cr-meta",
        "content": (
            "A meta-analysis of randomized trials found that intermittent fasting produced "
            "weight loss and improvements in metabolic markers that were broadly comparable "
            "to continuous calorie restriction. The benefits of intermittent fasting were "
            "not clearly superior to simply eating fewer calories overall."
        ),
    },
    {
        "title": "Limitations of intermittent fasting research",
        "url": "https://example.org/if-limitations",
        "content": (
            "Reviewers caution that much intermittent fasting research relies on small "
            "samples and short durations. Adherence is often poor and dropout rates are "
            "high. There is little long-term data on cardiovascular outcomes or mortality, "
            "so firm conclusions about long-term metabolic health remain premature."
        ),
    },
    {
        "title": "Trial finds no metabolic advantage from meal timing",
        "url": "https://example.org/no-advantage-trial",
        "content": (
            "In a controlled feeding study matched for total calories, intermittent fasting "
            "did not improve insulin sensitivity more than a standard three-meal pattern. "
            "The researchers reported that meal timing alone did not change metabolic "
            "markers once calorie intake was held constant."
        ),
    },
    {
        "title": "A brief cultural history of fasting",
        "url": "https://example.org/fasting-history",
        "content": (
            "Fasting has featured in religious and cultural practice for millennia, from "
            "Lent to Ramadan. Historical accounts describe fasting as a spiritual "
            "discipline rather than a medical intervention, and rarely record any "
            "physiological measurements."
        ),
    },
]
