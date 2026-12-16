<script setup lang="ts">
defineProps<{question:string}>()
</script>
<template><details class="quiz"><summary>{{question}}</summary><slot/></details></template>
