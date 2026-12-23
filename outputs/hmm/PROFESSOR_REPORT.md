# Unit 4: Delhi vs Mumbai — observed density-class transitions

## Formula

P(i→j) = N(i→j) / total regions starting in i.

This estimates **2001 to 2011 decade transitions**, not yearly Markov dynamics.

## Counts

{
  "Overall": {
    "regions": 11,
    "changed_class": 3,
    "transition_counts": [
      [
        3,
        1,
        0
      ],
      [
        0,
        2,
        1
      ],
      [
        0,
        1,
        3
      ]
    ],
    "unobserved_start_states": []
  },
  "Delhi": {
    "regions": 9,
    "changed_class": 1,
    "transition_counts": [
      [
        3,
        1,
        0
      ],
      [
        0,
        2,
        0
      ],
      [
        0,
        0,
        3
      ]
    ],
    "unobserved_start_states": []
  },
  "Mumbai": {
    "regions": 2,
    "changed_class": 2,
    "transition_counts": [
      [
        0,
        0,
        0
      ],
      [
        0,
        0,
        1
      ],
      [
        0,
        1,
        0
      ]
    ],
    "unobserved_start_states": [
      "Low"
    ]
  }
}

## Not estimated

HMM emission probabilities, Forward–Backward, Viterbi, and Kalman filter. Only two observations per region; no validated state-space measurement model.
