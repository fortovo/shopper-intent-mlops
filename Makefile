.PHONY: train serve test demo ui stop
train:
	dvc repro
	dvc metrics show

serve:
	docker compose up --build -d --wait

test:
	python -m unittest -v test_pipeline

demo:
	python demo.py

ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001

stop:
	docker compose down
