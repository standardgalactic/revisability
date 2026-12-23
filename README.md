# revisability

Experimental architectures for learning, maintaining, compressing, and repairing knowledge under changing evidence.

This repository holds the exact reference code for the monograph Learning and Repair. Everything except reader.py uses only the Python standard library. The code favours being easy to check over being fast, and several routines, such as the search for minimal supports, take exponential time and are meant for small stores.

## Running the tests

From this folder, run

    python3 -m unittest

Most tests compare a procedure with a slower direct computation on many small random cases with fixed seeds. Passing them supports the corresponding claims without proving them.

## The learned reader

reader.py trains a small character-level network from random weights to turn each sentence into a record, which the exact code then reasons over. It needs PyTorch; a GPU is used if one is found and is not required.

    pip install torch
    python3 reader.py

The defaults train for 1500 steps and write the weights and results.json under runs/. Results are reported for familiar wording, for real object and room names never seen in training, and for sentence forms never seen, together with the score of a perfect reader on the same questions. reading.py holds the data and scoring and needs no PyTorch.

## How many forms are needed

study.py trains a fresh reader on 2, 4, 8, 16 and then 25 report forms of each kind, with three seeds each, and scores report sentences only. The forms are in wording.py in three groups: those that may be trained on, rearrangements that use only words found in the first group, and forms that depend on a word the first group never uses. The last group shows what variety of forms alone cannot supply, since nothing in training says what the new word means.

    python3 study.py

A finished run is saved under runs/study and skipped the next time, so the study can be stopped and resumed. The table is written to runs/study/summary.txt. A reader that extracts nothing still answers some questions correctly, because unknown or undetermined is often the right answer, so the answer scores should be read against that floor.

## What is here

The file repair_store.py covers the justification store, least closure, incremental and indexed repair, repair that stops where nothing changes, minimal supports, resolution of conflicts, copied records and attribution, stratified defaults, intervals of validity, temporal order, readings with probabilities, rule containment in Datalog, revisional equivalence of finite machines, histories of records, and one step of field transport.

The file system.py implements the objects, transitions, forgetting, replay and status of the system specification, and test_system.py checks its propositions and several of its requirements.

The file world.py generates ordering worlds with corrections from a seed, renders them as one revising history or as separate restatements for the control condition, and includes four shortcut models that see only part of the evidence. New queries leave these models close to the commonest answer. Repeated queries still give the model that counts which side a name has stood on a gain of several points over it, which any experiment should report. test_world.py checks reproducibility, the answers, the control and the leakage.

The file bench.py measures residual error, collateral error and repair cost over the changes in generated histories, for two exact methods and four deliberately flawed ones. Run python3 bench.py to print the table. The accuracy of each system before a change is shown beside the error rates, because a system that always answers undetermined otherwise looks good on them. test_bench.py checks these properties.

The file persist.py generates worlds in which objects move between rooms, reports arrive late and out of order, and wrong reports are withdrawn and replaced. It includes exact and flawed systems and four shortcut models, and python3 persist.py prints their measures. test_persist.py checks its answers against the two persistence rules of the book.

The file test_repair_store.py checks the core procedures. The file test_copies_conflicts.py checks early stopping, conflict resolution and attribution through chains of copies. The file test_worked_trace.py follows the construction example of an installation, an inspection, the fitting of trim and a disputed invoice date.

## What is missing

Modality, scope and intervals of validity in propositions, record-time queries, the full answer structure, consolidated components beyond their registration, worlds with defaults, delayed effects and interventions, and the separate restatement used as a control for persistence worlds are still to be written. The state is copied on every event and conflicts are resolved by exhaustive search, so system.py is a reference for small cases only. reader.py trains on only two sentence forms of each kind and reads no report sentence in the form it holds out; study.py measures what more forms change. Other neural components are still to be written and will be tested against the exact ones.



## Licensing

Copyright © 2026 Flyxion.

The software, including the reference implementations, experimental
procedures, benchmarks, and test suites, is distributed under the
[MIT License](LICENSE).

The accompanying monograph, *Learning and Repair*, including its
LaTeX source and original illustrations, is distributed under the
[Creative Commons Attribution 4.0 International License](paper/LICENSE).
