Utilizziamo un'unica codebase basata su Isaac Lab, mantenendo l'infrastruttura il più semplice possibile. Ogni riga di codice deve essere letta e compresa.

**Sviluppo e testing**

Lo sviluppo avviene localmente, senza Docker.

- **PC senza GPU NVIDIA:** Isaac Lab con Newton su CPU, utilizzando versioni semplificate dei sensori e dei digital twin quando necessario.
- **PC con GPU NVIDIA:** Isaac Lab con Newton o Isaac Sim, a seconda delle necessità.

Le diverse implementazioni dei sensori devono mantenere la stessa interfaccia verso la policy.

**Training**

Il training avviene sempre in Docker su GPU, utilizzando Newton di default e Isaac Sim quando necessario.

Ogni esperimento è identificato da un commit Git e un file YAML di configurazione.

1. Lo sviluppatore testa il codice localmente e lo pubblica su GitHub.
2. Se non dispone di una GPU, comunica al team il commit e la configurazione da utilizzare.
3. Chi ha un PC disponibile avvia il training tramite un unico comando.
4. Metriche, configurazioni, checkpoint e policy vengono caricati automaticamente su Databricks tramite MLflow.
5. Lo sviluppatore scarica la policy e la testa localmente.

**Evoluzione futura**

Quando avremo un server condiviso, automatizzeremo la presa in carico delle richieste di training mantenendo invariato il resto del workflow.

**Prima verifica tecnica:** eseguire un environment Go2 su CPU con Newton e testare localmente una policy allenata su GPU.