import type {Theme} from 'vitepress'
import Layout from './Layout.vue'
import ArgparseDemo from './components/ArgparseDemo.vue'
import Quiz from './components/Quiz.vue'
import Diagram from './components/Diagram.vue'
import 'katex/dist/katex.min.css'
import './style.css'
export default {
  Layout,
  enhanceApp({app}){
    app.component('ArgparseDemo',ArgparseDemo)
    app.component('Quiz',Quiz)
    app.component('Diagram',Diagram)
  }
} satisfies Theme
