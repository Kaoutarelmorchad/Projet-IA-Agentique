
"""Orchestrateur principal de l'Agent 2."""

from src.agent2.data_processing import load_agent2_data
from src.agent2.forecasting import load_model
from src.agent2.signal_generator import (
    generate_demand_signals,
    save_demand_signals,
)


class DemandForecastingAgent:
    """Agent de prévision de la demande commerciale."""

    def __init__(self):
        self.model = None
        self.data = None
        self.signals = None

    def initialize(self):
        """Charge le modèle et les prévisions existantes."""

        print("\n" + "=" * 60)
        print("INITIALISATION DE L'AGENT 2")
        print("=" * 60)

        self.model = load_model()
        self.data = load_agent2_data()

        print("\nInitialisation terminée.")

    def generate_signals(self):
        """Génère les signaux à partir des prévisions validées."""

        if self.data is None:
            raise RuntimeError(
                "L'agent doit être initialisé avant cette opération."
            )

        self.signals = generate_demand_signals(
            self.data["json"]
        )

        return self.signals

    def run(self):
        """Exécute le processus complet de l'Agent 2."""

        self.initialize()

        signals = self.generate_signals()

        output_path = save_demand_signals(signals)

        print("\n" + "=" * 60)
        print("AGENT 2 - EXÉCUTION TERMINÉE")
        print("=" * 60)
        print("Modèle :", type(self.model).__name__)
        print("Prévisions :", len(self.data["forecasts"]))
        print(
            "Signaux quotidiens :",
            signals["summary"]["daily_signal_count"]
        )
        print(
            "Signaux catégories :",
            signals["summary"]["category_signal_count"]
        )
        print("Fichier :", output_path)

        return signals


if __name__ == "__main__":
    agent = DemandForecastingAgent()
    agent.run()
