.PHONY: test demo bench fuzz serve

PYTHONPATH ?= src

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) python3 -m aramid_bath_align.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) python3 -m aramid_bath_align.cli bench --items 1500 --batch-size 50

fuzz:
	PYTHONPATH=$(PYTHONPATH) python3 -m aramid_bath_align.cli fault-replay

serve:
	PYTHONPATH=$(PYTHONPATH) python3 -m aramid_bath_align.cli serve --host 0.0.0.0 --port 8000
