"""Shared code for the CS584 brain-to-text project.

Submodules are imported explicitly (`from b2t import data, metrics`) so that the n-gram environment
(no torch-2/h5py) and the RNN environment can each import only what they support.
"""
